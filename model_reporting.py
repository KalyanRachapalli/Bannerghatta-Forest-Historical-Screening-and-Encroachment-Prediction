"""Display helpers for repeated spatial validation results."""
from math import isfinite

WEAK_RANK_WARNING = "Model ranking is weak in this run; treat the ranks as low-confidence leads"
SPATIAL_MODELS = (
    ("random_forest_all_features", "Random Forest"),
    ("forest_edge_only", "Distance to forest edge only"),
    ("distance_to_road_only", "Distance to road only"),
)


def weak_spatial_rank(metrics):
    mean = (metrics or {}).get("spatial_cv", {}).get("roc_auc", {}).get("mean")
    return isinstance(mean, (float, int)) and isfinite(mean) and mean < 0.60


def spatial_comparison_rows(metrics):
    comparisons = metrics.get("model_comparisons", {})
    rows = []
    for key, name in SPATIAL_MODELS:
        scores = (metrics.get("spatial_cv", {}) if key == "random_forest_all_features"
                  else comparisons.get(key, {}))
        auc, pr = scores.get("roc_auc", {}), scores.get("pr_auc", {})
        rows.append({"Model": name, "ROC-AUC mean": auc.get("mean"), "ROC-AUC SD": auc.get("std"),
                     "PR-AUC mean": pr.get("mean"), "PR-AUC SD": pr.get("std"),
                     "Status": "Unavailable" if auc.get("mean") is None else "Evaluated",
                     "Note": scores.get("reason", "")})
    return rows
