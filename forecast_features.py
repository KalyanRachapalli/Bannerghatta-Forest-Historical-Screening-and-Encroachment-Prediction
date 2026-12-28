"""Anchor-dated raster predictors and spatially thinned training cohorts."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, uniform_filter

from feature_policy import assert_features_precede_t0
from forecast_data import BUILT, BUILT_PROB_BAND, NODATA, TREE, annual_path

TRAIN = tuple((year, year + horizon) for year in range(2016, 2021)
              for horizon in (1, 2, 3) if year + horizon <= 2021)
TEST = ((2021, 2024), (2022, 2025), (2023, 2026))
REFIT = tuple((year, year + horizon) for year in range(2016, 2026)
              for horizon in (1, 2, 3) if year + horizon <= 2026)
DISTANCE_LIMIT = 20_000
FEATURES = ("d_edge", "d_built", "d_boundary", "slope", "elevation", "aspect_sin", "aspect_cos",
            "hist_loss_rate", "ndvi", "nbr", "bsi", "ndvi_trend", "ndvi_std", "nbr_trend",
            "nbr_std", "bsi_trend", "bsi_std", "history_years", "rain_anomaly", "horizon_years")


NEIGHBORHOODS = (100, 250, 500)
EXTRA_FEATURES = (*(f"built_fraction_{size}m" for size in NEIGHBORHOODS),
                  *(f"forest_loss_rate_{size}m" for size in NEIGHBORHOODS),
                  "ndvi_slope_last_3", "ndvi_declines_last_3", "anchor_toa")


def read_roads(path: Path | None, *, require_refit=False, base_year=2026):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    roads = {}
    anchors = range(2016, 2027) if require_refit else sorted({*range(2016, 2024), base_year})
    for year in anchors:
        if str(year) not in data:
            raise ValueError(f"Dated OSM snapshots need a verified file for anchor year {year}.")
        entry = data[str(year)]
        day = date.fromisoformat(entry["as_of"])
        if not date(year, 1, 1) <= day <= date(year, 4, 30):
            raise ValueError(f"Road snapshot for {year} must be dated January–April of that anchor.")
        road_file = (path.parent / entry["path"]).resolve(strict=True)
        roads[year] = (day.isoformat(), road_file)
    return roads


def feature_dates(anchor: int, road_day: str | None = None, *, extra_features=False, prior_years=None):
    """Use an exclusive May 1 cutoff after the anchor's dry season."""
    cutoff = f"{anchor}-05-01"
    earlier = max(2016, anchor - 5)
    expected = tuple(range(earlier, anchor))
    history = expected if prior_years is None else tuple(prior_years)
    sparse = history != expected
    periods = {
        feature: {"name": feature, "start": f"{anchor}-01-01", "end": f"{anchor}-04-30"}
        for feature in ("d_edge", "d_built", "ndvi", "nbr", "bsi")
    }
    for key in ("hist_loss_rate", "ndvi_trend", "ndvi_std", "nbr_trend", "nbr_std", "bsi_trend",
                "bsi_std", "history_years"):
        two_point = sparse and len(history) == 1 and key.endswith("_trend")
        periods[key] = ({"name": key, "start": f"{history[0]}-01-01",
                         "end": f"{anchor if two_point else history[-1]}-04-30"}
                        if history else {"name": key, "temporal_scope": "static"})
    periods["rain_anomaly"] = {"name": "rain_anomaly", "start": f"{anchor - 1}-01-01", "end": f"{anchor - 1}-12-31"}
    for key in ("d_boundary", "slope", "elevation", "aspect_sin", "aspect_cos", "horizon_years"):
        periods[key] = {"name": key, "temporal_scope": "static"}
    if road_day:
        periods["d_road"] = {"name": "d_road", "start": road_day, "end": road_day}
    if extra_features:
        recent = tuple(year for year in history if year >= anchor - 2)
        for name in EXTRA_FEATURES:
            start = end = anchor
            if name.startswith("forest_loss_rate_"):
                if len(recent) < 2:
                    periods[name] = {"name": name, "temporal_scope": "static"}
                    continue
                start, end = recent
            elif name.startswith("ndvi_"):
                start = recent[0] if recent else history[-1] if history else anchor
            periods[name] = {"name": name, "start": f"{start}-01-01", "end": f"{end}-04-30"}
    assert_features_precede_t0(periods.values(), cutoff)
    return periods


def _distance(mask, pixels):
    if not mask.any():
        return np.full(len(pixels[0]), DISTANCE_LIMIT, dtype="float32")
    result = distance_transform_edt(~mask)[pixels] * 10.0
    return np.minimum(result, DISTANCE_LIMIT).astype("float32")


def _ratio(a, b):
    return np.divide(a - b, a + b, out=np.zeros_like(a), where=(a + b) > 1e-7)


def _indices(image):
    red, nir, swir1, swir2, blue = image[:5]
    return np.stack((_ratio(nir, red), _ratio(nir, swir2), _ratio(swir1 + red, nir + blue)))


def _valid_spectrum(image):
    return (np.isfinite(image[:5]) & (image[:5] != NODATA)).all(axis=0)


def _prior_features(anchor, pixels, prior_paths, current_indices):
    """Fit pixel-wise moments on up to five strictly earlier dry seasons."""
    size = len(pixels[0])
    count = np.zeros(size, dtype="int16")
    sums = np.zeros((3, size), dtype="float32")
    squares = np.zeros_like(sums)
    sum_time_value = np.zeros_like(sums)
    sum_time = np.zeros(size, dtype="float32")
    sum_time2 = np.zeros_like(sum_time)
    early_toa = np.zeros(size, dtype=bool)
    opportunities = np.zeros(size, dtype="int16")
    losses = np.zeros(size, dtype="int16")
    previous = None
    for year, path in prior_paths.items():
        with rasterio.open(path) as source:
            data = source.read((1, 2, 3, 4, 5, 9, 10))[:, pixels[0], pixels[1]]
        valid = _valid_spectrum(data)
        values = _indices(data)
        values[:, ~valid] = 0
        elapsed = year - anchor
        count += valid
        sums += values
        squares += values ** 2
        sum_time += elapsed * valid
        sum_time2 += elapsed ** 2 * valid
        sum_time_value += elapsed * values
        early_toa |= valid & (data[5] == 1)
        cover = data[6]
        if previous is not None:
            eligible = (previous == TREE) & np.isin(cover, np.arange(9))
            opportunities += eligible
            losses += eligible & (cover != TREE)
        previous = cover
    denominator = np.maximum(count, 1)
    std = np.sqrt(np.maximum(0, squares / denominator - (sums / denominator) ** 2))
    time_variance = sum_time2 - sum_time ** 2 / denominator
    trends = np.divide(sum_time_value - sums * sum_time / denominator, time_variance,
                       out=np.zeros_like(sums), where=time_variance > 0)
    if len(prior_paths) == 1 and anchor > max(2016, anchor - 5) + 1:
        # A single older snapshot provides a rate only when paired with the anchor.
        paired = count == 1
        trends[:, paired] = (np.stack([values[paired] for values in current_indices]) - sums[:, paired]) / (
            anchor - next(iter(prior_paths)))
    missing = np.full(size, -1, dtype="float32")
    rate = np.divide(losses, opportunities, out=missing, where=opportunities > 0)
    return rate, trends, std, count, early_toa


def _neighborhood_ratio(numerator, denominator, size, pixels):
    # Window widths are approximately 100, 250 and 500 m on the 10 m grid.
    width = (size // 10) | 1
    count = uniform_filter(np.asarray(denominator, dtype="float32"), size=width, mode="constant")[pixels]
    events = uniform_filter(np.asarray(numerator, dtype="float32"), size=width, mode="constant")[pixels]
    return np.divide(events, count, out=np.full_like(events, -1), where=count > 0)


def _extra_predictors(year, pixels, inside, known_cover, current_cover, ndvi, toa, prior_paths):
    """Neighborhood context and recent NDVI history available by the anchor."""
    built = known_cover & (current_cover == BUILT)
    columns = [_neighborhood_ratio(built, known_cover, width, pixels) for width in NEIGHBORHOODS]
    history = []
    recent_years = [prior for prior in prior_paths if prior >= year - 2]
    for prior in recent_years or list(prior_paths)[-1:]:
        with rasterio.open(prior_paths[prior]) as source:
            cover = source.read(10)
            red, nir = source.read((1, 2))[:, pixels[0], pixels[1]]
        valid = np.isfinite(red) & np.isfinite(nir) & (red != NODATA) & (nir != NODATA)
        history.append((prior, cover, _ratio(nir, red), valid))
    if len(history) == 2:
        earlier, recent = history[0][1], history[1][1]
        eligible = inside & (earlier == TREE) & np.isin(recent, np.arange(9))
        loss = eligible & (recent != TREE)
        columns.extend(_neighborhood_ratio(loss, eligible, width, pixels) for width in NEIGHBORHOODS)
    else:
        columns.extend(np.full(len(ndvi), -1, dtype="float32") for _ in NEIGHBORHOODS)

    # If an intermediate season is missing, use the actual time between the two observed seasons.
    previous = ndvi
    slope = np.zeros_like(ndvi)
    declines = np.zeros_like(ndvi)
    if history:
        prior, _, previous, valid = history[-1]
        slope[valid] = (ndvi[valid] - previous[valid]) / (year - prior)
        declines += valid & (ndvi < previous)
    if len(history) == 2:
        older_year, _, older, older_valid = history[0]
        slope[older_valid] = (ndvi[older_valid] - older[older_valid]) / (year - older_year)
        declines += valid & older_valid & (previous < older)
    return [*columns, slope, declines, toa]


def anchor_predictors(root, year, profile, mask, boundary, road=None, *, extra_features=False, spatial_only=False):
    road_day, road_path = road or (None, None)
    prior_paths = {}
    if not spatial_only:
        for prior in range(max(2016, year - 5), year):
            path = annual_path(root, prior)
            if path.is_file():
                prior_paths[prior] = path
    dates = feature_dates(year, road_day, extra_features=extra_features, prior_years=prior_paths)
    with rasterio.open(annual_path(root, year)) as source:
        image = source.read(tuple(range(1, 12)))
    available = mask & _valid_spectrum(image) & np.isfinite(image[5:9]).all(axis=0)
    available &= (image[5:8] != NODATA).all(axis=0) & np.isin(image[8], [0, 1])
    forest = available & (image[9] == TREE)
    pixels = np.where(forest)
    known_cover = mask & np.isin(image[9], np.arange(9))
    edges = known_cover & (image[9] != TREE)
    boundary_cells = rasterize([boundary.boundary], out_shape=mask.shape, transform=profile["transform"],
                               all_touched=True).astype(bool)
    distances = [_distance(cells, pixels) for cells in (edges, known_cover & (image[9] == BUILT), boundary_cells)]
    anchor = image[:, pixels[0], pixels[1]]
    ndvi, nbr, bsi = _indices(anchor)
    extras = (_extra_predictors(year, pixels, mask, known_cover, image[9], ndvi, anchor[8], prior_paths)
              if extra_features else [])
    del image
    if spatial_only:
        rate = np.full_like(ndvi, -1)
        trends = std = np.zeros((3, len(ndvi)), dtype="float32")
        history_count = np.zeros_like(ndvi)
        early_toa = np.zeros(len(ndvi), dtype=bool)
    else:
        rate, trends, std, history_count, early_toa = _prior_features(year, pixels, prior_paths, (ndvi, nbr, bsi))
    aspect = np.deg2rad(anchor[7])
    rain = anchor[10]
    if not (np.isfinite(rain) & (rain != NODATA)).all():
        raise ValueError(f"{year}: CHIRPS is missing at one or more eligible forest pixels.")
    columns = [*distances, anchor[6], anchor[5], np.sin(aspect), np.cos(aspect), rate, ndvi, nbr, bsi,
               trends[0], std[0], trends[1], std[1], trends[2], std[2], history_count, rain, np.zeros_like(rain)]
    if road_path:
        frame = gpd.read_file(road_path).to_crs(profile["crs"])
        road_cells = rasterize(frame.geometry, out_shape=mask.shape, transform=profile["transform"],
                               all_touched=True).astype(bool)
        columns.append(_distance(road_cells, pixels))
    columns.extend(extras)
    transform = profile["transform"]
    xy = np.column_stack((transform.c + (pixels[1] + .5) * 10, transform.f - (pixels[0] + .5) * 10))
    return np.column_stack(columns).astype("float32"), xy, pixels, (anchor[8] == 1) | early_toa, dates


def _endpoint(root, year, pixels, threshold):
    with rasterio.open(annual_path(root, year)) as source:
        bands = [10, 9]
        if threshold is not None:
            if BUILT_PROB_BAND not in source.descriptions:
                raise ValueError(f"{year} does not have a {BUILT_PROB_BAND} band. Use a forecast bundle with built probabilities.")
            bands.append(source.descriptions.index(BUILT_PROB_BAND) + 1)
        rows, cols = pixels
        if not len(rows):
            data = np.empty((len(bands), 0), dtype="float32")
        else:
            top, left = int(rows.min()), int(cols.min())
            window = Window(left, top, int(cols.max()) - left + 1, int(rows.max()) - top + 1)
            data = source.read(bands, window=window)[:, rows - top, cols - left]
    land, toa = data[:2]
    suitable = np.isin(toa, [0, 1])
    argmax = np.isin(land, np.arange(9)) & suitable, land == BUILT
    if threshold is None:
        return argmax, None, toa == 1
    score = data[2]
    probability = suitable & (score >= 0) & (score <= 1), score >= threshold
    return argmax, probability, toa == 1


def _persistent(endpoint, following):
    observed, positive = endpoint
    next_observed, next_positive = following
    return observed & (~positive | next_observed), positive & next_positive


def _label_changes(base, variant, name):
    base_observed, base_positive = base
    observed, positive = variant
    return {f"{name}_changed": int(((positive != base_positive) & observed & base_observed).sum()),
            f"{name}_excluded": int((base_observed & ~observed).sum()),
            f"{name}_added": int((observed & ~base_observed).sum())}


def labeled_outcomes(root, end, pixels, *, persistence=False, built_prob_threshold=None,
                     outcome_cutoff=None, diagnostics=None):
    """Apply optional training labels, with follow-up observations bounded by the cutoff."""
    base, probability, toa = _endpoint(root, end, pixels, built_prob_threshold)
    selected = base if probability is None else probability
    if probability is not None and diagnostics is not None:
        diagnostics.update(_label_changes(base, probability, "probability"))
    if persistence:
        next_year = end + 1
        # For clean training, never read a follow-up observation past 2021.
        follow = (outcome_cutoff is None or next_year <= outcome_cutoff) and annual_path(root, next_year).is_file()
        if follow:
            next_base, next_probability, _ = _endpoint(root, next_year, pixels, built_prob_threshold)
            persistent = _persistent(base, next_base)
            selected = persistent if next_probability is None else _persistent(selected, next_probability)
        else:
            persistent = base
        if diagnostics is not None:
            diagnostics["persistence_follow_up"] = next_year if follow else "endpoint_only"
            diagnostics.update(_label_changes(base, persistent, "persistence"))
    if diagnostics is not None:
        diagnostics.update(_label_changes(base, selected, "combined"))
    eligible, labels = selected
    return eligible, labels.astype("uint8"), toa


def thin_sample(y, xy, max_samples, min_distance, seed, *, neg_ratio=1):
    """Select both classes with a shared minimum Euclidean distance."""
    rng = np.random.default_rng(seed)
    candidates = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    count = min(max_samples // (1 + neg_ratio), len(candidates[0]) // neg_ratio, len(candidates[1]))
    targets = (count * neg_ratio, count)
    if count == 0:
        return np.empty(0, dtype=int)
    chosen = [[], []]
    occupied = {}
    cells = np.floor(xy / min_distance).astype("int64")
    for i in range(max(map(len, candidates))):
        if not any(i < len(group) and len(chosen[label]) < targets[label] for label, group in enumerate(candidates)):
            break
        for label, group in enumerate(candidates):
            if len(chosen[label]) >= targets[label] or i >= len(group):
                continue
            index = group[i]
            a, b = cells[index]
            neighbors = (j for u in range(a - 1, a + 2) for v in range(b - 1, b + 2)
                         for j in occupied.get((u, v), ()))
            if any(np.sum((xy[index] - xy[j]) ** 2) < min_distance ** 2 for j in neighbors):
                continue
            chosen[label].append(index)
            occupied.setdefault((a, b), []).append(index)
    balanced = min(len(chosen[0]) // neg_ratio, len(chosen[1]))
    return np.asarray(chosen[0][:balanced * neg_ratio] + chosen[1][:balanced], dtype=int)

