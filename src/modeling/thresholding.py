"""Chronological F2-score threshold tuning via TunedThresholdClassifierCV."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, fbeta_score, make_scorer
from sklearn.model_selection import TimeSeriesSplit, TunedThresholdClassifierCV

from src.data.validation import assert_feature_matrix_safe

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD: float = 0.50
SAFETY_BETA: float = 2.0


@dataclass
class ThresholdTuningResult:
    """Outputs from chronological F2 threshold optimization on the training window."""

    tuned_classifier: TunedThresholdClassifierCV
    raw_estimator: Any
    best_threshold: float
    cv_best_f2: float
    cv_default_metrics: dict[str, Any]
    cv_tuned_metrics: dict[str, Any]
    recall_delta: float
    f2_delta: float
    threshold_curve: dict[str, list[float]]
    oof_sample_count: int
    oof_positive_count: int


def compute_binary_metrics_at_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
    *,
    beta: float = SAFETY_BETA,
) -> dict[str, Any]:
    """Compute precision, recall, F-beta, and raw confusion counts at a probability cutoff."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")

    y_pred = (y_scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f_beta = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
    n_total = len(y_true)
    pos_preds = tp + fp

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f2": f_beta,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "positive_predictions": pos_preds,
        "predicted_positive_rate": float(pos_preds / n_total) if n_total > 0 else 0.0,
    }


def compute_oof_probabilities(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splitter: TimeSeriesSplit,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect strictly out-of-fold probabilities across TimeSeriesSplit validation folds."""
    assert_feature_matrix_safe(X_train)
    oof_y_parts: list[np.ndarray] = []
    oof_score_parts: list[np.ndarray] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splitter.split(X_train)):
        y_tr = y_train[tr_idx]
        if len(np.unique(y_tr)) < 2:
            raise ValueError(f"CV fold {fold_idx} training split contains only one class.")
        est = clone(estimator)
        est.fit(X_train[tr_idx], y_tr)
        scores = est.predict_proba(X_train[va_idx])[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite probabilities produced in CV fold {fold_idx}.")
        oof_y_parts.append(y_train[va_idx])
        oof_score_parts.append(scores)

    y_oof = np.concatenate(oof_y_parts).astype(np.int64)
    scores_oof = np.concatenate(oof_score_parts).astype(np.float64)
    if int(y_oof.sum()) == 0:
        raise ValueError("Out-of-fold validation predictions contain zero positive events.")
    return y_oof, scores_oof


def build_threshold_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    n_points: int = 99,
    beta: float = SAFETY_BETA,
) -> dict[str, list[float]]:
    """Build compact threshold-vs-precision/recall/F2 curve arrays for plots and JSON."""
    if n_points < 5:
        raise ValueError(f"n_points must be >= 5, got {n_points}.")

    thresholds = np.linspace(0.01, 0.99, n_points)
    precisions: list[float] = []
    recalls: list[float] = []
    f2_scores: list[float] = []
    pos_rates: list[float] = []

    for thr in thresholds:
        m = compute_binary_metrics_at_threshold(y_true, y_scores, float(thr), beta=beta)
        precisions.append(m["precision"])
        recalls.append(m["recall"])
        f2_scores.append(m["f2"])
        pos_rates.append(m["predicted_positive_rate"])

    return {
        "thresholds": [float(t) for t in thresholds],
        "precision": precisions,
        "recall": recalls,
        "f2": f2_scores,
        "positive_rate": pos_rates,
    }


def tune_f2_threshold(
    base_estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splitter: TimeSeriesSplit,
    *,
    beta: float = SAFETY_BETA,
    n_thresholds: int = 100,
    random_state: int = 42,
) -> ThresholdTuningResult:
    """Tune the binary cutoff for safety-first F2-Score using chronological CV."""
    assert_feature_matrix_safe(X_train)
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}.")
    if n_thresholds < 10:
        raise ValueError(f"n_thresholds must be >= 10, got {n_thresholds}.")

    scorer = make_scorer(fbeta_score, beta=beta, zero_division=0)
    tuned = TunedThresholdClassifierCV(
        estimator=clone(base_estimator),
        scoring=scorer,
        response_method="predict_proba",
        cv=cv_splitter,
        thresholds=n_thresholds,
        refit=True,
        store_cv_results=True,
        random_state=random_state,
    )
    tuned.fit(X_train, y_train)

    best_threshold = float(tuned.best_threshold_)
    cv_best_f2 = float(tuned.best_score_)
    # Reuse the already-refitted estimator to avoid paying for a second fit.
    raw_estimator = tuned.estimator_

    y_oof, scores_oof = compute_oof_probabilities(
        clone(base_estimator),
        X_train,
        y_train,
        cv_splitter,
    )
    cv_default = compute_binary_metrics_at_threshold(
        y_oof, scores_oof, DEFAULT_THRESHOLD, beta=beta
    )
    cv_tuned = compute_binary_metrics_at_threshold(
        y_oof, scores_oof, best_threshold, beta=beta
    )
    curve = build_threshold_curve(y_oof, scores_oof, n_points=99, beta=beta)

    recall_delta = float(cv_tuned["recall"] - cv_default["recall"])
    f2_delta = float(cv_tuned["f2"] - cv_default["f2"])

    logger.info(
        "F2 threshold tuned | best_thr=%.4f | cv_f2=%.4f | OOF recall %.3f -> %.3f (delta %+.3f)",
        best_threshold,
        cv_best_f2,
        cv_default["recall"],
        cv_tuned["recall"],
        recall_delta,
    )

    return ThresholdTuningResult(
        tuned_classifier=tuned,
        raw_estimator=raw_estimator,
        best_threshold=best_threshold,
        cv_best_f2=cv_best_f2,
        cv_default_metrics=cv_default,
        cv_tuned_metrics=cv_tuned,
        recall_delta=recall_delta,
        f2_delta=f2_delta,
        threshold_curve=curve,
        oof_sample_count=int(len(y_oof)),
        oof_positive_count=int(y_oof.sum()),
    )
