"""Unit tests for M2 estimators, Optuna tuning, F2 thresholding, selection, and plots."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.config import FEATURE_ORDER
from src.data.splitter import DatasetBundle
from src.modeling import (
    MODEL_NAME_HGB,
    MODEL_NAME_LOGREG,
    ModelRunResult,
    build_estimator,
    build_hgb_classifier,
    build_logreg_pipeline,
    compute_binary_metrics_at_threshold,
    compute_permutation_importance,
    evaluate_cv_pr_auc,
    plot_optuna_history,
    plot_threshold_sweep,
    select_winning_model,
    train_and_select_models,
    tune_f2_threshold,
    tune_model_hyperparameters,
)


# ---------------------------------------------------------------------------
# Estimator Factory & In-Fold Imputation Tests
# ---------------------------------------------------------------------------
def test_estimator_factories_handle_nans_without_warnings(synthetic_bundle: DatasetBundle) -> None:
    X = synthetic_bundle.X_train
    y = synthetic_bundle.y_train
    assert np.isnan(X).any()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lr_l2 = build_estimator(
            MODEL_NAME_LOGREG,
            {"C": 0.5, "l1_ratio": 0.0, "class_weight": "balanced"},
        )
        lr_l1 = build_logreg_pipeline(C=0.5, l1_ratio=1.0, class_weight=None)
        hgb = build_estimator(
            MODEL_NAME_HGB,
            {"max_iter": 25, "max_leaf_nodes": 15, "min_samples_leaf": 10},
        )
        for est in (lr_l2, lr_l1, hgb):
            est.fit(X, y)
            proba = est.predict_proba(X)
            assert proba.shape == (len(X), 2)
            assert np.isfinite(proba).all()
            assert (proba >= 0.0).all() and (proba <= 1.0).all()

    assert not caught, f"Unexpected warnings: {[(w.category.__name__, str(w.message)) for w in caught]}"


def test_estimator_validation_and_size_caps() -> None:
    with pytest.raises(ValueError):
        build_logreg_pipeline(C=0.0)
    with pytest.raises(ValueError):
        build_logreg_pipeline(l1_ratio=1.0, solver="lbfgs")
    with pytest.raises(ValueError):
        build_logreg_pipeline(l1_ratio=0.5, solver="liblinear")
    with pytest.raises(ValueError):
        build_logreg_pipeline(class_weight="auto")
    with pytest.raises(ValueError):
        build_hgb_classifier(max_iter=999)
    with pytest.raises(ValueError):
        build_hgb_classifier(max_leaf_nodes=256)
    with pytest.raises(ValueError):
        build_estimator("random_forest")


def test_logreg_imputation_is_strictly_in_fold(synthetic_bundle: DatasetBundle) -> None:
    X_base = synthetic_bundle.X_train.copy()
    y = synthetic_bundle.y_train
    tr_idx, va_idx = next(synthetic_bundle.cv_splitter.split(X_base))

    X_poisoned = X_base.copy()
    X_poisoned[va_idx, FEATURE_ORDER.index("gap")] = 359.0
    X_poisoned[va_idx, FEATURE_ORDER.index("dmin")] = 175.0

    est_a = build_logreg_pipeline(random_state=42)
    est_b = build_logreg_pipeline(random_state=42)
    est_a.fit(X_base[tr_idx], y[tr_idx])
    est_b.fit(X_poisoned[tr_idx], y[tr_idx])

    np.testing.assert_allclose(
        est_a.named_steps["imputer"].statistics_,
        est_b.named_steps["imputer"].statistics_,
    )
    np.testing.assert_allclose(
        est_a.named_steps["scaler"].mean_,
        est_b.named_steps["scaler"].mean_,
    )


# ---------------------------------------------------------------------------
# Optuna Hyperparameter Tuning Tests
# ---------------------------------------------------------------------------
def test_optuna_tuning_is_deterministic_and_beats_base_rate(
    synthetic_bundle: DatasetBundle,
) -> None:
    base_rate = float(synthetic_bundle.y_train.mean())
    res_a = tune_model_hyperparameters(
        MODEL_NAME_LOGREG,
        synthetic_bundle.X_train,
        synthetic_bundle.y_train,
        synthetic_bundle.cv_splitter,
        n_trials=4,
        random_seed=42,
    )
    res_b = tune_model_hyperparameters(
        MODEL_NAME_LOGREG,
        synthetic_bundle.X_train,
        synthetic_bundle.y_train,
        synthetic_bundle.cv_splitter,
        n_trials=4,
        random_seed=42,
    )

    assert res_a.n_trials == 4
    assert len(res_a.trials_records) == 4
    assert res_a.best_cv_pr_auc == pytest.approx(res_b.best_cv_pr_auc)
    assert res_a.best_params == res_b.best_params
    assert res_a.best_cv_pr_auc > base_rate

    best_curve = [r["best_so_far"] for r in res_a.trials_records]
    assert best_curve == sorted(best_curve)


def test_evaluate_cv_pr_auc_handles_hgb_with_nans(synthetic_bundle: DatasetBundle) -> None:
    scores = evaluate_cv_pr_auc(
        lambda: build_hgb_classifier(max_iter=20, max_leaf_nodes=15, min_samples_leaf=10),
        synthetic_bundle.X_train,
        synthetic_bundle.y_train,
        synthetic_bundle.cv_splitter,
    )
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert float(np.mean(scores)) > float(synthetic_bundle.y_train.mean())


# ---------------------------------------------------------------------------
# F2 Threshold Tuning Tests
# ---------------------------------------------------------------------------
def test_f2_threshold_tuning_accepts_nans_and_improves_recall_on_imbalanced_data(
    synthetic_bundle: DatasetBundle,
) -> None:
    est = build_hgb_classifier(
        max_iter=40,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        class_weight=None,
        random_state=42,
    )
    res = tune_f2_threshold(
        est,
        synthetic_bundle.X_train,
        synthetic_bundle.y_train,
        synthetic_bundle.cv_splitter,
        n_thresholds=60,
        random_state=42,
    )

    assert 0.0 < res.best_threshold < 1.0
    assert res.raw_estimator is res.tuned_classifier.estimator_
    assert res.cv_tuned_metrics["recall"] >= res.cv_default_metrics["recall"]
    assert res.cv_tuned_metrics["f2"] >= res.cv_default_metrics["f2"]
    assert len(res.threshold_curve["thresholds"]) == 99
    assert res.oof_positive_count > 0

    # Ensure predictions work cleanly with NaN sensor telemetry.
    preds = res.tuned_classifier.predict(synthetic_bundle.X_train[:25])
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_binary_metrics_confusion_counts() -> None:
    y_true = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    y_scores = np.array([0.1, 0.6, 0.2, 0.8, 0.4], dtype=np.float64)
    m = compute_binary_metrics_at_threshold(y_true, y_scores, threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["positive_predictions"] == 2


# ---------------------------------------------------------------------------
# Model Selection, Isolation, Permutation Importance, Plots & Joblib Tests
# ---------------------------------------------------------------------------
def _make_stub_result(name: str, pr_auc: float, f2: float) -> ModelRunResult:
    empty_metrics = {"recall": 0.5, "precision": 0.5, "f2": f2}
    return ModelRunResult(
        model_name=name,
        fitted_estimator=None,
        raw_estimator=None,
        best_params={},
        best_threshold=0.35,
        cv_pr_auc_mean=pr_auc,
        cv_pr_auc_std=0.01,
        cv_fold_scores=[pr_auc],
        cv_best_f2=f2,
        cv_default_metrics=empty_metrics,
        cv_tuned_metrics=empty_metrics,
        threshold_curve={"thresholds": [], "precision": [], "recall": [], "f2": [], "positive_rate": []},
        trials_records=[],
        n_trials=1,
        random_seed=42,
        training_base_rate=0.02,
        oof_sample_count=100,
        oof_positive_count=2,
    )


def test_select_winning_model_tie_breakers_and_base_rate_gate() -> None:
    # Higher PR-AUC wins.
    c1 = {
        MODEL_NAME_LOGREG: _make_stub_result(MODEL_NAME_LOGREG, 0.45, 0.60),
        MODEL_NAME_HGB: _make_stub_result(MODEL_NAME_HGB, 0.62, 0.55),
    }
    assert select_winning_model(c1, training_base_rate=0.02).winner.model_name == MODEL_NAME_HGB

    # Exact PR-AUC tie breaks by higher F2.
    c2 = {
        MODEL_NAME_LOGREG: _make_stub_result(MODEL_NAME_LOGREG, 0.50, 0.65),
        MODEL_NAME_HGB: _make_stub_result(MODEL_NAME_HGB, 0.50, 0.55),
    }
    assert select_winning_model(c2, training_base_rate=0.02).winner.model_name == MODEL_NAME_LOGREG

    # Exact PR-AUC and F2 tie prefers simpler baseline model.
    c3 = {
        MODEL_NAME_HGB: _make_stub_result(MODEL_NAME_HGB, 0.50, 0.60),
        MODEL_NAME_LOGREG: _make_stub_result(MODEL_NAME_LOGREG, 0.50, 0.60),
    }
    assert select_winning_model(c3, training_base_rate=0.02).winner.model_name == MODEL_NAME_LOGREG

    # Base-rate sanity gate fails when PR-AUC <= base rate.
    c4 = {MODEL_NAME_LOGREG: _make_stub_result(MODEL_NAME_LOGREG, 0.015, 0.20)}
    with pytest.raises(RuntimeError):
        select_winning_model(c4, training_base_rate=0.02, require_above_base_rate=True)


def test_train_and_select_end_to_end_never_touches_test_and_roundtrips_joblib(
    synthetic_bundle: DatasetBundle,
    tmp_path: Path,
) -> None:
    bundle = copy.copy(synthetic_bundle)
    # Poison test arrays to prove M2 selection never touches test data.
    bundle.X_test = np.full_like(synthetic_bundle.X_test, np.nan)
    bundle.y_test = np.full_like(synthetic_bundle.y_test, -1)

    selection = train_and_select_models(
        bundle,
        n_trials=3,
        random_seed=42,
        n_thresholds=40,
    )
    assert set(selection.candidates.keys()) == {MODEL_NAME_LOGREG, MODEL_NAME_HGB}
    assert selection.beat_base_rate is True
    assert len(selection.cv_comparison_table) == 2

    winner = selection.winner
    artifact_path = tmp_path / "clf.joblib"
    joblib.dump(winner.fitted_estimator, artifact_path)
    reloaded = joblib.load(artifact_path)

    sample_X = synthetic_bundle.X_test
    sample_y = synthetic_bundle.y_test
    np.testing.assert_array_equal(
        reloaded.predict(sample_X),
        winner.fitted_estimator.predict(sample_X),
    )
    np.testing.assert_allclose(
        reloaded.predict_proba(sample_X),
        winner.fitted_estimator.predict_proba(sample_X),
    )
    assert float(average_precision_score(sample_y, reloaded.predict_proba(sample_X)[:, 1])) > float(
        sample_y.mean()
    )

    imp = compute_permutation_importance(
        winner.raw_estimator,
        sample_X,
        sample_y,
        n_repeats=3,
        random_state=42,
    )
    assert imp["scoring"] == "average_precision"
    assert len(imp["features"]) == len(FEATURE_ORDER)
    means = [item["importance_mean"] for item in imp["features"]]
    assert means == sorted(means, reverse=True)

    optuna_png = plot_optuna_history(
        winner.trials_records,
        tmp_path / "optuna_history.png",
        model_name=winner.model_name,
        base_rate=winner.training_base_rate,
    )
    sweep_png = plot_threshold_sweep(
        winner.threshold_curve,
        winner.best_threshold,
        tmp_path / "threshold_sweep.png",
        model_name=winner.model_name,
    )
    assert optuna_png.exists() and optuna_png.stat().st_size > 10_000
    assert sweep_png.exists() and sweep_png.stat().st_size > 10_000
