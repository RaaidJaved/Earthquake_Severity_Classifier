"""Estimator factories for Logistic Regression baseline and HistGradientBoosting.

All builders return pure scikit-learn estimators that operate strictly on
positional `(n, 7)` float64 NumPy arrays matching `src.config.FEATURE_ORDER`
so serialized artifacts load cleanly inside Vercel's inference-only runtime
without importing any training module.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME_LOGREG: str = "logistic_regression"
MODEL_NAME_HGB: str = "hist_gradient_boosting"
SUPPORTED_MODEL_NAMES: tuple[str, ...] = (MODEL_NAME_LOGREG, MODEL_NAME_HGB)

# Conservative upper bounds keep serialized `models/clf.joblib` compact for Vercel Hobby.
HGB_MAX_ITER_CAP: int = 500
HGB_MAX_LEAF_NODES_CAP: int = 127

_VALID_CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")
_VALID_LR_SOLVERS: frozenset[str] = frozenset({"lbfgs", "liblinear", "saga"})


def _validate_class_weight(class_weight: str | None) -> None:
    if class_weight not in _VALID_CLASS_WEIGHTS:
        raise ValueError(
            f"Unsupported class_weight {class_weight!r}; expected None or 'balanced'."
        )


def _resolve_logreg_solver(l1_ratio: float, solver: str | None) -> str:
    if not (0.0 <= l1_ratio <= 1.0):
        raise ValueError(f"l1_ratio must be in [0.0, 1.0], got {l1_ratio}.")

    if solver is None:
        if l1_ratio == 0.0:
            return "lbfgs"
        if l1_ratio == 1.0:
            return "liblinear"
        return "saga"

    if solver not in _VALID_LR_SOLVERS:
        raise ValueError(
            f"Unsupported solver {solver!r}; expected one of {sorted(_VALID_LR_SOLVERS)}."
        )
    if solver == "lbfgs" and l1_ratio != 0.0:
        raise ValueError("Solver 'lbfgs' only supports l1_ratio=0.0 (L2 penalty).")
    if solver == "liblinear" and l1_ratio not in (0.0, 1.0):
        raise ValueError("Solver 'liblinear' only supports l1_ratio=0.0 (L2) or 1.0 (L1).")
    return solver


def build_logreg_pipeline(
    *,
    C: float = 1.0,
    l1_ratio: float = 0.0,
    solver: str | None = None,
    class_weight: str | None = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """Build the baseline Logistic Regression pipeline with in-fold imputation and scaling.

    Uses scikit-learn 1.9's `l1_ratio` API (`0.0` = L2, `1.0` = L1) to avoid
    deprecated `penalty` warnings while keeping imputation and scaling strictly
    inside every CV fold.
    """
    if C <= 0.0:
        raise ValueError(f"C must be > 0, got {C}.")
    if max_iter < 100:
        raise ValueError(f"max_iter must be >= 100, got {max_iter}.")
    _validate_class_weight(class_weight)
    resolved_solver = _resolve_logreg_solver(l1_ratio, solver)

    clf = LogisticRegression(
        C=C,
        l1_ratio=l1_ratio,
        solver=resolved_solver,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def build_hgb_classifier(
    *,
    learning_rate: float = 0.05,
    max_iter: int = 200,
    max_leaf_nodes: int = 31,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.1,
    max_features: float = 1.0,
    class_weight: str | None = "balanced",
    early_stopping: bool = False,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    """Build a HistGradientBoostingClassifier with native NaN handling and size caps.

    `early_stopping` defaults to `False` so every `TimeSeriesSplit` fold trains
    deterministically without holding out an internal random validation split.
    """
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
    if not (1 <= max_iter <= HGB_MAX_ITER_CAP):
        raise ValueError(
            f"max_iter must be in [1, {HGB_MAX_ITER_CAP}], got {max_iter}."
        )
    if not (2 <= max_leaf_nodes <= HGB_MAX_LEAF_NODES_CAP):
        raise ValueError(
            f"max_leaf_nodes must be in [2, {HGB_MAX_LEAF_NODES_CAP}], got {max_leaf_nodes}."
        )
    if max_depth is not None and max_depth < 1:
        raise ValueError(f"max_depth must be None or >= 1, got {max_depth}.")
    if min_samples_leaf < 1:
        raise ValueError(f"min_samples_leaf must be >= 1, got {min_samples_leaf}.")
    if l2_regularization < 0.0:
        raise ValueError(f"l2_regularization must be >= 0, got {l2_regularization}.")
    if not (0.0 < max_features <= 1.0):
        raise ValueError(f"max_features must be in (0.0, 1.0], got {max_features}.")
    _validate_class_weight(class_weight)

    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_features=max_features,
        class_weight=class_weight,
        early_stopping=early_stopping,
        random_state=random_state,
    )


def build_estimator(
    model_name: str,
    params: dict[str, Any] | None = None,
    *,
    random_state: int = 42,
) -> Pipeline | HistGradientBoostingClassifier:
    """Dispatch estimator construction by canonical model name."""
    kwargs = dict(params) if params is not None else {}
    kwargs.setdefault("random_state", random_state)

    if model_name == MODEL_NAME_LOGREG:
        return build_logreg_pipeline(**kwargs)
    if model_name == MODEL_NAME_HGB:
        return build_hgb_classifier(**kwargs)

    raise ValueError(
        f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
    )
