"""Seeded Optuna hyperparameter tuning optimizing TimeSeriesSplit PR-AUC."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from src.data.validation import assert_feature_matrix_safe
from src.modeling.estimators import (
    MODEL_NAME_HGB,
    MODEL_NAME_LOGREG,
    SUPPORTED_MODEL_NAMES,
    build_estimator,
)

logger = logging.getLogger(__name__)


@dataclass
class HyperparameterStudyResult:
    """Structured Optuna study output ready for thresholding (M2) and MLflow logging (M3)."""

    model_name: str
    best_params: dict[str, Any]
    best_cv_pr_auc: float
    best_cv_pr_auc_std: float
    best_cv_fold_scores: list[float]
    best_trial_number: int
    n_trials: int
    random_seed: int
    trials_records: list[dict[str, Any]]


def suggest_logreg_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample Logistic Regression hyperparameters compatible with scikit-learn 1.9+."""
    penalty_kind = trial.suggest_categorical("penalty_kind", ["l2", "l1"])
    if penalty_kind == "l1":
        l1_ratio = 1.0
        solver = "liblinear"
    else:
        l1_ratio = 0.0
        solver = "lbfgs"

    return {
        "C": float(trial.suggest_float("C", 1e-4, 1e2, log=True)),
        "l1_ratio": l1_ratio,
        "solver": solver,
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }


def suggest_hgb_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample HistGradientBoosting hyperparameters capped for Vercel Hobby bundle size."""
    return {
        "learning_rate": float(trial.suggest_float("learning_rate", 0.01, 0.2, log=True)),
        "max_iter": int(trial.suggest_int("max_iter", 100, 400, step=25)),
        "max_leaf_nodes": int(trial.suggest_int("max_leaf_nodes", 15, 63)),
        "max_depth": trial.suggest_categorical("max_depth", [None, 3, 5, 7, 10]),
        "min_samples_leaf": int(trial.suggest_int("min_samples_leaf", 10, 100)),
        "l2_regularization": float(
            trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True)
        ),
        "max_features": float(trial.suggest_float("max_features", 0.6, 1.0)),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "early_stopping": False,
    }


def _suggest_params_for_model(model_name: str, trial: optuna.Trial) -> dict[str, Any]:
    if model_name == MODEL_NAME_LOGREG:
        return suggest_logreg_params(trial)
    if model_name == MODEL_NAME_HGB:
        return suggest_hgb_params(trial)
    raise ValueError(
        f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
    )


def evaluate_cv_pr_auc(
    estimator_factory: Callable[[], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splitter: TimeSeriesSplit,
) -> list[float]:
    """Evaluate an estimator sequentially across chronological folds using PR-AUC."""
    assert_feature_matrix_safe(X_train)
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have identical lengths.")

    base_est = estimator_factory()
    fold_scores: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splitter.split(X_train)):
        y_tr = y_train[tr_idx]
        y_va = y_train[va_idx]
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"CV fold {fold_idx} training split contains only one class.")
        if len(np.unique(y_va)) < 2:
            raise ValueError(f"CV fold {fold_idx} validation split contains only one class.")

        est = clone(base_est)
        est.fit(X_train[tr_idx], y_tr)
        scores = est.predict_proba(X_train[va_idx])[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite probabilities produced in CV fold {fold_idx}.")
        fold_scores.append(float(average_precision_score(y_va, scores)))

    return fold_scores


def tune_model_hyperparameters(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splitter: TimeSeriesSplit,
    *,
    n_trials: int = 30,
    random_seed: int = 42,
    timeout_seconds: float | None = None,
) -> HyperparameterStudyResult:
    """Run a seeded Optuna TPE study maximizing mean TimeSeriesSplit PR-AUC."""
    if model_name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(
            f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODEL_NAMES}."
        )
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")

    assert_feature_matrix_safe(X_train)
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have identical lengths.")

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    prev_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=f"eq_severity_{model_name}",
        )

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_params_for_model(model_name, trial)
            fold_scores = evaluate_cv_pr_auc(
                lambda: build_estimator(model_name, params, random_state=random_seed),
                X_train,
                y_train,
                cv_splitter,
            )
            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores))
            trial.set_user_attr("estimator_params", params)
            trial.set_user_attr("fold_scores", fold_scores)
            trial.set_user_attr("cv_pr_auc_std", std_score)
            return mean_score

        started = time.perf_counter()
        study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout_seconds,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - started
    finally:
        optuna.logging.set_verbosity(prev_verbosity)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(f"Optuna study for '{model_name}' completed zero successful trials.")

    trials_records: list[dict[str, Any]] = []
    best_so_far = float("-inf")
    for trial in sorted(study.trials, key=lambda t: t.number):
        value = float(trial.value) if trial.value is not None else None
        if value is not None and value > best_so_far:
            best_so_far = value
        duration = (
            float(trial.duration.total_seconds())
            if trial.duration is not None
            else None
        )
        record: dict[str, Any] = {
            "trial_number": int(trial.number),
            "state": trial.state.name,
            "cv_pr_auc": value,
            "best_so_far": None if best_so_far == float("-inf") else float(best_so_far),
            "cv_pr_auc_std": trial.user_attrs.get("cv_pr_auc_std"),
            "fold_scores": list(trial.user_attrs.get("fold_scores", [])),
            "duration_seconds": duration,
        }
        for key, val in trial.params.items():
            record[f"param_{key}"] = val
        trials_records.append(record)

    best_trial = study.best_trial
    best_params = dict(best_trial.user_attrs["estimator_params"])
    best_fold_scores = [float(s) for s in best_trial.user_attrs["fold_scores"]]
    best_std = float(best_trial.user_attrs["cv_pr_auc_std"])

    logger.info(
        "Optuna finished for %s | trials=%d | best_pr_auc=%.4f (+/- %.4f) | elapsed=%.2fs",
        model_name,
        len(completed),
        float(best_trial.value),
        best_std,
        elapsed,
    )

    return HyperparameterStudyResult(
        model_name=model_name,
        best_params=best_params,
        best_cv_pr_auc=float(best_trial.value),
        best_cv_pr_auc_std=best_std,
        best_cv_fold_scores=best_fold_scores,
        best_trial_number=int(best_trial.number),
        n_trials=len(completed),
        random_seed=random_seed,
        trials_records=trials_records,
    )
