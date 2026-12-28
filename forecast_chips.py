"""Leakage-aware, lazy annual Sentinel-2 chip loading for optional image models.

Rasterio and NumPy are part of the base forecast stack. PyTorch is deliberately
not imported here: objects from :class:`AnnualChipDataset` can be wrapped by a
torch DataLoader when the optional dependency is installed.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

from feature_policy import assert_features_precede_t0
from forecast_data import BUILT, NODATA, annual_path

MAX_HISTORY = 4
SEED = 42


def chip_years(anchor: int, history: int = MAX_HISTORY) -> tuple[int | None, ...]:
    """Return strictly earlier annual composites and anchor, oldest first.

    An annual composite is January through April of its named year. 2016's
    absent history is represented by ``None`` and later a zero chip/mask.
    """
    if history < 0:
        raise ValueError("history must be non-negative")
    first = max(2016, anchor - history)
    available = list(range(first, anchor + 1))
    return tuple([None] * (history + 1 - len(available)) + available)


def assert_chip_dates(anchor: int, years: tuple[int | None, ...]) -> None:
    """Check every annual image represented by a chip ends before May 1."""
    cutoff = f"{anchor}-05-01"
    periods = []
    for year in years:
        if year is not None:
            periods.append({"name": f"annual_sentinel2_{year}", "start": f"{year}-01-01",
                            "end": f"{year}-04-30"})
    assert_features_precede_t0(periods, cutoff)
    if any(year is not None and year > anchor for year in years):
        raise ValueError("Image chips may not contain imagery after their anchor year.")


def chip_purge_distance(block_size_m: float, chip_size: int, pixel_size_m: float = 10.) -> float:
    """Existing half-block purge plus the chip radius in map units."""
    if chip_size < 1 or chip_size % 2 != 1 or pixel_size_m <= 0 or block_size_m <= 0:
        raise ValueError("chip_size must be positive and odd; map sizes must be positive")
    return block_size_m / 2 + (chip_size // 2) * pixel_size_m


def purge_spatial_folds(folds, xy: np.ndarray, minimum_distance_m: float):
    """Purge training centers whose chips could overlap validation chips."""
    from scipy.spatial import cKDTree

    result = []
    for train, valid in folds:
        if not len(valid):
            continue
        gap = cKDTree(xy[valid]).query(xy[train], k=1)[0]
        kept = train[gap >= minimum_distance_m]
        result.append((kept, valid))
    return result


@dataclass(frozen=True)
class ChipRow:
    anchor_year: int
    row: int
    col: int
    label: int


class AnnualChipDataset:
    """On-demand annual raster chips; compatible with ``torch.utils.data``.

    Each item has ``image`` shaped ``(time, channels, height, width)``,
    ``valid`` (one validity channel per time point), ``horizon_years`` and
    ``label``. Missing annual history and raster-edge padding are zero-filled.
    Channel order is reflectance (red/NIR/SWIR1/SWIR2/blue), NDVI/NBR/BSI,
    elevation/slope/aspect sine/aspect cosine, nine Dynamic World classes,
    built mask, prior-year rain anomaly, TOA flag, distance-to-built, validity.
    """

    CHANNELS_PER_YEAR = 26

    def __init__(self, root: Path, rows: list[ChipRow], *, chip_size: int = 33,
                 history: int = MAX_HISTORY, horizon_years: int = 3,
                 cache_years: int = 2):
        if chip_size not in (17, 33, 65):
            raise ValueError("chip_size must be one of 17, 33, or 65")
        if horizon_years < 1 or cache_years < 0:
            raise ValueError("horizon_years must be positive and cache_years non-negative")
        self.root = Path(root)
        self.rows = tuple(rows)
        self.chip_size = chip_size
        self.history = history
        self.horizon_years = int(horizon_years)
        self.cache_years = int(cache_years)
        self._sources: dict[int, rasterio.io.DatasetReader] = {}
        self._distance: OrderedDict[int, np.ndarray] = OrderedDict()
        self._normalization = None
        for row in self.rows:
            years = chip_years(row.anchor_year, history)
            assert_chip_dates(row.anchor_year, years)
            for year in years:
                if year is not None and not annual_path(self.root, year).is_file():
                    raise FileNotFoundError(annual_path(self.root, year))

    def __len__(self):
        return len(self.rows)

    def close(self):
        for source in self._sources.values():
            source.close()
        self._sources.clear()
        self._distance.clear()

    def set_normalization(self, stats):
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)
        if mean.shape != (self.CHANNELS_PER_YEAR - 1,) or std.shape != mean.shape or np.any(std <= 0):
            raise ValueError("normalization statistics do not match the chip channels")
        self._normalization = (mean, std)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sources"] = {}
        state["_distance"] = OrderedDict()
        return state

    def _source(self, year):
        source = self._sources.get(year)
        if source is None:
            source = rasterio.open(annual_path(self.root, year))
            self._sources[year] = source
        return source

    def _window(self, year: int | None, row: int, col: int):
        size = self.chip_size
        if year is None:
            return np.zeros((self.CHANNELS_PER_YEAR, size, size), dtype=np.float32)
        source = self._source(year)
        radius = size // 2
        top, left = row - radius, col - radius
        # Rasterio boundless reads provide edge padding; the mask identifies it.
        raw = source.read(tuple(range(1, 12)), window=rasterio.windows.Window(left, top, size, size),
                          boundless=True, fill_value=NODATA, out_dtype="float32")
        valid = (np.isfinite(raw[:5]) & (raw[:5] != NODATA)).all(axis=0)
        red, nir, swir1, swir2, blue = raw[:5]
        def ratio(a, b):
            return np.divide(a - b, a + b, out=np.zeros_like(a), where=np.abs(a + b) > 1e-7)
        ndvi, nbr, bsi = ratio(nir, red), ratio(nir, swir2), ratio(swir1 + red, nir + blue)
        aspect = np.deg2rad(np.where(raw[7] == NODATA, 0, raw[7]))
        cover = raw[9]
        one_hot = np.stack([cover == label for label in range(9)]).astype(np.float32)
        built = (cover == BUILT).astype(np.float32)
        full_distance = self._distance_to_built(year, source)
        dist = np.full((size, size), 20_000, dtype=np.float32)
        r0, c0 = max(top, 0), max(left, 0)
        r1, c1 = min(top + size, source.height), min(left + size, source.width)
        if r1 > r0 and c1 > c0:
            dist[r0 - top:r1 - top, c0 - left:c1 - left] = full_distance[r0:r1, c0:c1]
        channels = np.concatenate((raw[:5], np.stack((ndvi, nbr, bsi, raw[5], raw[6],
                                  np.sin(aspect), np.cos(aspect))), one_hot,
                                  built[None], raw[10:11], raw[8:9], dist[None], valid[None].astype(np.float32)), axis=0)
        channels[~np.isfinite(channels)] = 0
        channels[:-1, ~valid] = 0
        channels[-1] = valid.astype(np.float32)
        if self._normalization is not None:
            mean, std = self._normalization
            channels[:-1] = (channels[:-1] - mean[:, None, None]) / std[:, None, None]
            channels[:-1, ~valid] = 0
        return channels.astype(np.float32, copy=False)

    def _distance_to_built(self, year, source):
        if year in self._distance:
            self._distance.move_to_end(year)
            return self._distance[year]
        cover = source.read(10)
        known = np.isin(cover, np.arange(9))
        built = known & (cover == BUILT)
        if built.any():
            distance = (distance_transform_edt(~built) * abs(source.transform.a)).astype(np.float32)
            distance = np.minimum(distance, 20_000)
        else:
            distance = np.full(cover.shape, 20_000, dtype=np.float32)
        distance[~known] = 20_000
        self._distance[year] = distance
        while len(self._distance) > self.cache_years:
            self._distance.popitem(last=False)
        return distance

    def __getitem__(self, index):
        item = self.rows[index]
        years = chip_years(item.anchor_year, self.history)
        assert_chip_dates(item.anchor_year, years)
        image = np.stack([self._window(year, item.row, item.col) for year in years])
        return {"image": image, "valid": image[:, -1:],
                "horizon_years": np.float32(self.horizon_years),
                "label": np.float32(item.label)}


def normalization_stats(dataset: AnnualChipDataset, indices: np.ndarray, *, max_rows: int = 2048):
    """Compute per-channel mean/std using TRAIN indices only."""
    indices = np.asarray(indices, dtype=np.int64)
    if not len(indices) or np.any(indices < 0) or np.any(indices >= len(dataset)):
        raise ValueError("normalization needs valid non-empty TRAIN indices")
    chosen = indices[:max_rows]
    count = np.zeros(dataset.CHANNELS_PER_YEAR, dtype=np.int64)
    total = np.zeros(dataset.CHANNELS_PER_YEAR, dtype=np.float64)
    squares = np.zeros(dataset.CHANNELS_PER_YEAR, dtype=np.float64)
    for index in chosen:
        image = dataset[index]["image"]
        valid = image[:, -1] > 0
        values = image[:, :-1]
        for channel in range(values.shape[1]):
            selected = values[:, channel][valid]
            count[channel] += selected.size
            total[channel] += selected.sum(dtype=np.float64)
            squares[channel] += np.square(selected, dtype=np.float64).sum(dtype=np.float64)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(squares, count, out=np.ones_like(squares), where=count > 0) - mean ** 2
    std = np.sqrt(np.maximum(variance, 1e-8))
    mean[~np.isfinite(mean)] = 0
    std[~np.isfinite(std)] = 1
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "train_indices": chosen.copy()}
