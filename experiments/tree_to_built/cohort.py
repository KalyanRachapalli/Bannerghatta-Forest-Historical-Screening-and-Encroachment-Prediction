"""Fixed-grid cohort and dated predictors for the Bannerghatta experiment."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, uniform_filter

SEED = 42
BLOCK_M = 4000
GAP_M = 2000
ANCHOR_YEAR = 2022
END_YEAR = 2024
CHECK_YEARS = (2023, 2024, 2025, 2026)
NODATA = -9999
TREE = 1
BUILT = 6
FEATURE_GROUPS = {
    "anchor": ("ndvi", "ndbi", "nbr", "bsi"),
    "terrain": ("elevation_m", "slope_deg"),
    "landscape": ("distance_to_2020_built_m", "distance_to_2020_non_tree_m",
                  "built_share_250m", "built_share_500m"),
    "history": ("ndvi_slope_2020_2022", "ndbi_slope_2020_2022",
                "ndvi_std_2020_2022", "ndbi_std_2020_2022"),
    "context": ("mean_ndvi_250m", "mean_ndbi_250m", "mean_bsi_500m"),
}
NAMES = tuple(name for group in FEATURE_GROUPS.values() for name in group)
PROVENANCE = {
    "anchor": "Sentinel-2 SR dry season January–April 2022.",
    "terrain": "SRTM elevation and slope from the anchor stack, February 2000 acquisition.",
    "landscape": "ESA WorldCover 2020 v100 classes 50 (built) and non-10 (non-tree), released October 2021.",
    "history": "Sentinel-2 SR dry seasons January–April 2020, 2021 and 2022.",
    "context": "Fixed spatial averages from Sentinel-2 SR January–April 2022.",
    "excluded": "No Dynamic World class, probability, change layer, coordinates or tile/block ID in design matrix. "
                "The archive OSM snapshot is dated December 2026. Historical road/settlement geometry, "
                "verified historical protected-area distance and nighttime lights are unavailable.",
}


@dataclass
class Cohort:
    x: np.ndarray
    xy: np.ndarray
    endpoint: np.ndarray
    persistent: np.ndarray
    evaluate: np.ndarray
    annual_classes: np.ndarray


class Archive:
    """Load only the requested target-year rows at each experiment phase."""

    def __init__(self, root: Path):
        self.root = root
        self.dedicated = root / "real_2021_2026"
        self.anchor = self.annual(ANCHOR_YEAR)
        with rasterio.open(self.anchor) as source:
            self.transform = source.transform
            self.crs = source.crs
            self.height, self.width = source.shape
            # Select the northern quarter of the raster bounds, snapped to 4 km blocks.
            self.holdout_y = int(BLOCK_M * np.round((source.bounds.bottom + .75 *
                                                   (source.bounds.top - source.bounds.bottom)) / BLOCK_M))
        if (self.transform.a, self.transform.e, self.transform.b, self.transform.d) != (10, -10, 0, 0):
            raise ValueError("The experiment requires the aligned 10 m north-up archive.")
        self.holdout_end = int(np.floor((self.transform.f - self.holdout_y) / 10))
        self.dev_start = int(np.ceil((self.transform.f - self.holdout_y + GAP_M) / 10))

    def annual(self, year: int) -> Path:
        directory = self.dedicated if year >= 2021 else self.root
        return directory / "forecast_annual" / f"annual_{year}.tif"

    def cover(self, year, start, end):
        return self.read(self.dedicated / f"dynamic_world_{year}.tif", (1,), start=start, end=end,
                         expected=("label",))[0]

    def read(self, path, bands, *, start=0, end=None, expected=None):
        with rasterio.open(path) as source:
            if (source.transform, source.crs, source.height, source.width) != (
                    self.transform, self.crs, self.height, self.width):
                raise ValueError(f"Unexpected raster grid in {path.name}.")
            if expected and tuple(source.descriptions[index - 1] for index in bands) != expected:
                raise ValueError(f"Unexpected bands in {path.name}.")
            return source.read(bands, window=Window(0, start, self.width, (end or self.height) - start))

    def predictors(self, start, end, tree_pixels, anchor_bands):
        sample_r, sample_c = tree_pixels
        global_r = sample_r + start
        anchor_indices = indices(anchor_bands)
        terrain = [anchor_bands[5, sample_r, sample_c], anchor_bands[6, sample_r, sample_c]]
        before = []
        for year in (2020, 2021):
            data = self.read(self.annual(year), (1, 2, 3, 4, 5), start=start, end=end,
                             expected=("red", "nir", "swir1", "swir2", "blue"))
            before.append(indices(data[:, sample_r, sample_c])[:2])
        ndvi, ndbi, _, _ = anchor_indices[:, sample_r, sample_c]
        history = np.stack([*before, np.stack((ndvi, ndbi))])
        full_history = np.isfinite(history).all(axis=0)
        trends = np.where(full_history, (history[2] - history[0]) / 2, np.nan)
        deviations = np.where(full_history, np.std(history, axis=0), np.nan)

        worldcover = self.read(self.root / "esa_worldcover_2020_10m.tif", 1)
        mapped = worldcover > 0
        built = worldcover == 50
        distances = [distance(source, global_r, sample_c) for source in (built, mapped & (worldcover != 10))]
        built_shares = [neighborhood(built, mapped, width)[global_r, sample_c] for width in (25, 51)]
        # A 250 m halo keeps the same fixed local averages on both sides of the split.
        halo_start, halo_end = max(0, start - 25), min(self.height, end + 25)
        halo = self.read(self.anchor, (1, 2, 3, 4, 5), start=halo_start, end=halo_end)
        halo_indices = indices(halo)
        context = []
        for band, width in ((0, 25), (1, 25), (3, 51)):
            layer = halo_indices[band]
            context.append(neighborhood(layer, np.isfinite(layer), width)[global_r - halo_start, sample_c])
        return np.column_stack((anchor_indices[:, sample_r, sample_c].T, *terrain,
                                *distances, *built_shares, trends.T, deviations.T, *context)).astype("float32")

    def cohort(self, *, holdout=False):
        start, end = (0, self.holdout_end) if holdout else (self.dev_start, self.height)
        source_names = ("red", "nir", "swir1", "swir2", "blue", "elevation_m", "slope_deg")
        anchor = self.read(self.anchor, (1, 2, 3, 4, 5, 6, 7), start=start, end=end,
                           expected=source_names)
        eligible = (self.cover(ANCHOR_YEAR, start, end) == TREE) & (np.isfinite(anchor[:5]) & (anchor[:5] >= 0)).all(axis=0)
        # A label-independent 30 m sampling grid is fixed for all evaluation.
        eligible_rows, eligible_cols = np.where(eligible)
        grid_sample = ((eligible_rows + start) % 3 == 1) & (eligible_cols % 3 == 1)
        eligible_rows, eligible_cols = eligible_rows[grid_sample], eligible_cols[grid_sample]
        grid_sample = np.ones(len(eligible_rows), dtype=bool)
        years = (END_YEAR,) if holdout else CHECK_YEARS
        covers = []
        for year in years:
            labels = self.cover(year, start, end)
            covers.append(labels[eligible_rows, eligible_cols])
        raw = np.stack(covers, axis=1)
        observed = np.isin(raw, np.arange(9))
        classes = np.where(observed, raw, -1).astype("int8")
        end_col = years.index(END_YEAR)
        endpoint = np.where(observed[:, end_col], classes[:, end_col] == BUILT, -1).astype("int8")
        persistent = np.full(len(raw), -1, dtype="int8")
        if not holdout:
            persistent[np.all(observed, axis=1) & ~np.any(classes == BUILT, axis=1)] = 0
            persistent[np.all(classes[:, end_col:] == BUILT, axis=1)] = 1
        use = endpoint >= 0
        rows, cols = eligible_rows[use], eligible_cols[use]
        xy = np.column_stack((self.transform.c + (cols + .5) * 10,
                              self.transform.f - (rows + start + .5) * 10))
        x = self.predictors(start, end, (rows, cols), anchor)
        return Cohort(x, xy, endpoint[use], persistent[use], grid_sample[use], classes[use])


def indices(reflectance):
    red, nir, swir1, swir2, blue = reflectance[:5]
    reflectance_good = (np.isfinite(reflectance[:5]) & (reflectance[:5] >= 0)).all(axis=0)

    def ratio(a, b):
        return np.divide(a - b, a + b, out=np.full_like(a, np.nan),
                         where=reflectance_good & ((a + b) > 1e-7))

    return np.stack([ratio(nir, red), ratio(swir1, nir), ratio(nir, swir2), ratio(swir1 + red, nir + blue)])


def distance(source, rows, cols):
    if not source.any():
        raise ValueError("A WorldCover distance mask has no source pixels.")
    return np.minimum(20_000, 10 * distance_transform_edt(~source)[rows, cols])


def neighborhood(layer, known, width):
    numerator = uniform_filter(np.where(known, layer, 0).astype("float32"), size=width, mode="constant")
    denominator = uniform_filter(known.astype("float32"), size=width, mode="constant")
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)



