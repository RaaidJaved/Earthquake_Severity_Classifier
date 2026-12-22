"""Model comparison, winner selection, final training orchestration, and importance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.inspection import permutation_importance

from src.config import FEATURE_ORDER
from src.data.splitter import DatasetBundle
from src.data.validation import assert_feature_matrix_safe
from src.modeling.estimators import (
    MODEL_NAME_HGB,
    MODEL_NAME_LOGREG,
    SUPPORTED_MODEL_NAMES,
    build_estimator,
)
from src.modeling.thresholding import SAFETY_BETA, tune_f2_threshold
from src.modeling.tuning import tune_model_hyperparameters

logger = logging.getLogger(__name__)

# Deterministic complexity tie-breaker: prefer simpler baseline model on exact ties.
_SIMPLICITY_PRIORITY: dict[str, int] = {
    MODEL_NAME_LOGREG: 0,
    MODEL_NAME_HGB: 1,
}


@dataclass
class ModelRunResult:
    """Frozen M2 -> M3 handoff object for each trained candidate model family."""

    model_name: str
    fitted_estimator: Any
    raw_estimator: Any
    best_params: dict[str, Any]
    best_threshold: float
    cv_pr_auc_mean: float
    cv_pr_auc_std: float
    cv_fold_scores: list[float]
    cv_best_f2: float
    cv_default_metrics: dict[str, Any]
    cv_tuned_metrics: dict[str, Any]
    threshold_curve: dict[str, list[float]]
    trials_records: list[dict[str, Any]]
    n_trials: int
    random_seed: int
    training_base_rate: float
    oof_sample_count: int
    oof_positive_count: int


@dataclass
class ModelSelectionResult:
    """Winner selection outcome comparing all candidate model families on CV."""

    winner: ModelRunResult
    candidates: dict[str, ModelRunResult]
    selection_reason: str
    beat_base_rate: bool
    cv_comparison_table: list[dict[str, Any]]


def run_candidate_pipeline(
    model_name: str,
    bundle: DatasetBundle,
    *,
    n_trials: int = 30,
    random_seed: int = 42,
    n_thresholds: int = 100,
    beta: float = SAFETY_BETA,
    timeout_seconds: float | None = None,
) -> ModelRunResult:
    """Tune hyperparameters (PR-AUC) and F2 threshold strictly on the 80% training split."""
    if model_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(
            f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
        )

    assert_feature_matrix_safe(bundle.X_train, bundle.feature_order)
    study_res = tune_model_hyperparameters(
        model_name,
        bundle.X_train,
        bundle.y_train,
        bundle.cv_splitter,
        n_trials=n_trials,
        random_seed=random_seed,
        timeout_seconds=timeout_seconds,
    )
    best_estimator = build_estimator(
        model_name,
        study_res.best_params,
        random_state=random_seed,
    )
    thr_res = tune_f2_threshold(
        best_estimator,
        bundle.X_train,
        bundle.y_train,
        bundle.cv_splitter,
        beta=beta,
        n_thresholds=n_thresholds,
        random_state=random_seed,
    )
    training_base_rate = float(bundle.y_train.mean())

    return ModelRunResult(
        model_name=model_name,
        fitted_estimator=thr_res.tuned_classifier,
        raw_estimator=thr_res.raw_estimator,
        best_params=study_res.best_params,
        best_threshold=thr_res.best_threshold,
        cv_pr_auc_mean=study_res.best_cv_pr_auc,
        cv_pr_auc_std=study_res.best_cv_pr_auc_std,
        cv_fold_scores=study_res.best_cv_fold_scores,
        cv_best_f2=thr_res.cv_best_f2,
        cv_default_metrics=thr_res.cv_default_metrics,
        cv_tuned_metrics=thr_res.cv_tuned_metrics,
        threshold_curve=thr_res.threshold_curve,
        trials_records=study_res.trials_records,
        n_trials=study_res.n_trials,
        random_seed=random_seed,
        training_base_rate=training_base_rate,
        oof_sample_count=thr_res.oof_sample_count,
        oof_positive_count=thr_res.oof_positive_count,
    )


def _rank_candidates(
    candidates: dict[str, ModelRunResult],
    *,
    tie_tolerance: float,
) -> tuple[ModelRunResult, str]:
    ordered = sorted(
        candidates.values(),
        key=lambda r: (
            r.cv_pr_auc_mean,
            r.cv_best_f2,
            -_SIMPLICITY_PRIORITY.get(r.model_name, 99),
        ),
        reverse=True,
    )
    top = ordered[0]
    if len(ordered) == 1:
        return top, f"Only candidate evaluated ({top.model_name})."

    runner_up = ordered[1]
    pr_gap = top.cv_pr_auc_mean - runner_up.cv_pr_auc_mean
    if pr_gap > tie_tolerance:
        reason = (
            f"Selected {top.model_name} for higher mean CV PR-AUC "
            f"({top.cv_pr_auc_mean:.4f} vs {runner_up.cv_pr_auc_mean:.4f}, "
            f"gain +{pr_gap:.4f})."
        )
        return top, reason

    # Within PR-AUC tie tolerance: break tie using CV F2, then model simplicity.
    tied = [r for r in ordered if (top.cv_pr_auc_mean - r.cv_pr_auc_mean) <= tie_tolerance]
    tied.sort(
        key=lambda r: (
            r.cv_best_f2,
            -_SIMPLICITY_PRIORITY.get(r.model_name, 99),
        ),
        reverse=True,
    )
    chosen = tied[0]
    other = next(r for r in tied if r.model_name != chosen.model_name)
    f2_gap = chosen.cv_best_f2 - other.cv_best_f2
    if f2_gap > tie_tolerance:
        reason = (
            f"CV PR-AUC tied within {tie_tolerance:.1e}; selected {chosen.model_name} "
            f"for higher CV F2-Score ({chosen.cv_best_f2:.4f} vs {other.cv_best_f2:.4f})."
        )
    else:
        reason = (
            f"CV PR-AUC and F2 tied within {tie_tolerance:.1e}; selected simpler model "
            f"{chosen.model_name}."
        )
    return chosen, reason


def select_winning_model(
    candidates: dict[str, ModelRunResult],
    training_base_rate: float,
    *,
    tie_tolerance: float = 1e-6,
    require_above_base_rate: bool = True,
) -> ModelSelectionResult:
    """Select the winning model by CV PR-AUC (tie-break: CV F2, then simplicity)."""
    if not candidates:
        raise ValueError("Cannot select a winning model from an empty candidates dict.")

    winner, reason = _rank_candidates(candidates, tie_tolerance=tie_tolerance)
    beat_base_rate = bool(winner.cv_pr_auc_mean > training_base_rate)

    if require_above_base_rate and not beat_base_rate:
        raise RuntimeError(
            f"Sanity gate failed: winning model '{winner.model_name}' CV PR-AUC "
            f"({winner.cv_pr_auc_mean:.4f}) did not exceed training base rate "
            f"({training_base_rate:.4f})."
        )

    table: list[dict[str, Any]] = []
    for res in sorted(candidates.values(), key=lambda r: r.cv_pr_auc_mean, reverse=True):
        lift = (
            float(res.cv_pr_auc_mean / training_base_rate)
            if training_base_rate > 0.0
            else 0.0
        )
        table.append(
            {
                "model_name": res.model_name,
                "cv_pr_auc_mean": res.cv_pr_auc_mean,
                "cv_pr_auc_std": res.cv_pr_auc_std,
                "cv_pr_auc_lift": lift,
                "cv_best_f2": res.cv_best_f2,
                "best_threshold": res.best_threshold,
                "oof_recall_default_050": res.cv_default_metrics["recall"],
                "oof_recall_tuned": res.cv_tuned_metrics["recall"],
                "oof_precision_tuned": res.cv_tuned_metrics["precision"],
                "oof_f2_tuned": res.cv_tuned_metrics["f2"],
                "is_winner": res.model_name == winner.model_name,
            }
        )

    logger.info("Model selection winner: %s | %s", winner.model_name, reason)
    return ModelSelectionResult(
        winner=winner,
        candidates=candidates,
        selection_reason=reason,
        beat_base_rate=beat_base_rate,
        cv_comparison_table=table,
    )


def train_and_select_models(
    bundle: DatasetBundle,
    *,
    n_trials: int = 30,
    random_seed: int = 42,
    n_thresholds: int = 100,
    beta: float = SAFETY_BETA,
    require_above_base_rate: bool = True,
    timeout_seconds: float | None = None,
) -> ModelSelectionResult:
    """Tune and compare baseline LR vs HGB strictly on the 80% training split."""
    candidates: dict[str, ModelRunResult] = {}
    for model_name in SUPPORTED_MODEL_NAMES:
        candidates[model_name] = run_candidate_pipeline(
            model_name,
            bundle,
            n_trials=n_trials,
            random_seed=random_seed,
            n_thresholds=n_thresholds,
            beta=beta,
            timeout_seconds=timeout_seconds,
        )

    return select_winning_model(
        candidates,
        float(bundle.y_train.mean()),
        require_above_base_rate=require_above_base_rate,
    )


def compute_permutation_importance(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str] = FEATURE_ORDER,
    scoring: str = "average_precision",
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute model-agnostic permutation feature importance sorted descending."""
    assert_feature_matrix_safe(X, feature_names)
    if len(X) != len(y):
        raise ValueError("X and y must have identical lengths.")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")

    result = permutation_importance(
        estimator,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    items = [
        {
            "feature": str(name),
            "importance_mean": float(result.importances_mean[idx]),
            "importance_std": float(result.importances_std[idx]),
        }
        for idx, name in enumerate(feature_names)
    ]
    items.sort(key=lambda item: item["importance_mean"], reverse=True)

    return {
        "scoring": scoring,
        "n_repeats": int(n_repeats),
        "features": items,
    }
