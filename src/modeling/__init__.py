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
from src.modeling.plots import (
    plot_optuna_history,
    plot_threshold_sweep,
)
from src.modeling.selector import (
    ModelRunResult,
    ModelSelectionResult,
    compute_permutation_importance,
    run_candidate_pipeline,
    select_winning_model,
    train_and_select_models,
)
from src.modeling.thresholding import (
    DEFAULT_THRESHOLD,
    SAFETY_BETA,
    ThresholdTuningResult,
    build_threshold_curve,
    compute_binary_metrics_at_threshold,
    compute_oof_probabilities,
    tune_f2_threshold,
)
from src.modeling.tuning import (
    HyperparameterStudyResult,
    evaluate_cv_pr_auc,
    suggest_hgb_params,
    suggest_logreg_params,
    tune_model_hyperparameters,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "HGB_MAX_ITER_CAP",
    "HGB_MAX_LEAF_NODES_CAP",
    "HyperparameterStudyResult",
    "MODEL_NAME_HGB",
    "MODEL_NAME_LOGREG",
    "ModelRunResult",
    "ModelSelectionResult",
    "SAFETY_BETA",
    "SUPPORTED_MODEL_NAMES",
    "ThresholdTuningResult",
    "build_estimator",
    "build_hgb_classifier",
    "build_logreg_pipeline",
    "build_threshold_curve",
    "compute_binary_metrics_at_threshold",
    "compute_oof_probabilities",
    "compute_permutation_importance",
    "evaluate_cv_pr_auc",
    "plot_optuna_history",
    "plot_threshold_sweep",
    "run_candidate_pipeline",
    "select_winning_model",
    "suggest_hgb_params",
    "suggest_logreg_params",
    "train_and_select_models",
    "tune_f2_threshold",
    "tune_model_hyperparameters",
]
