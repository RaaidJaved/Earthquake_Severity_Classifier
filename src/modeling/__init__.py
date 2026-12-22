"""ML modeling, optimization, thresholding, and selection package."""

from src.modeling.estimators import (
    HGB_MAX_ITER_CAP,
    HGB_MAX_LEAF_NODES_CAP,
    MODEL_NAME_HGB,
    MODEL_NAME_LOGREG,
    SUPPORTED_MODEL_NAMES,
    build_estimator,
    build_hgb_classifier,
    build_logreg_pipeline,
)

__all__ = [
    "HGB_MAX_ITER_CAP",
    "HGB_MAX_LEAF_NODES_CAP",
    "MODEL_NAME_HGB",
    "MODEL_NAME_LOGREG",
    "SUPPORTED_MODEL_NAMES",
    "build_estimator",
    "build_hgb_classifier",
    "build_logreg_pipeline",
]
