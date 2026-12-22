"""Deterministic chronological splitting, TimeSeriesSplit CV, and drift reporting."""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import (
    EVENT_ID_COLUMN,
    FEATURE_ORDER,
    FEATURE_SPECS,
    NULLABLE_FEATURES,
    ORDER_TIME_COLUMN,
    TARGET_COLUMN,
    TrainSettings,
)
from src.data.db import load_earthquakes_from_db
from src.data.validation import (
    DataQualityReport,
    DataValidationError,
    extract_feature_target_arrays,
    validate_and_clean,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FoldAudit:
    """Timestamp and class-balance diagnostics for a single TimeSeriesSplit fold."""

    fold: int
    train_rows: int
    val_rows: int
    train_positives: int
    val_positives: int
    train_positive_rate: float
    val_positive_rate: float
    train_start_utc: str
    train_end_utc: str
    val_start_utc: str
    val_end_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetBundle:
    """Frozen M1 -> M2/M3 handoff object containing leak-free splits and audit metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_times: np.ndarray
    test_times: np.ndarray
    train_ids: np.ndarray
    test_ids: np.ndarray
    feature_order: tuple[str, ...]
    cv_splitter: TimeSeriesSplit
    fold_audits: list[FoldAudit]
    dataset_sha256: str
    split_summary: dict[str, Any]
    feature_stats: dict[str, dict[str, Any]]
    drift_report: dict[str, Any]
    quality_report: dict[str, Any]


def _epoch_ms_to_iso(epoch_ms: int) -> str:
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def compute_dataset_sha256(cleaned_df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint independent of row order or index."""
    ordered = cleaned_df.sort_values(
        [ORDER_TIME_COLUMN, EVENT_ID_COLUMN], ascending=[True, True], kind="mergesort"
    )
    hasher = hashlib.sha256()
    header = ",".join((EVENT_ID_COLUMN, ORDER_TIME_COLUMN, TARGET_COLUMN, *FEATURE_ORDER))
    hasher.update((header + "\n").encode("utf-8"))

    ids = ordered[EVENT_ID_COLUMN].astype(str).to_numpy()
    times = ordered[ORDER_TIME_COLUMN].to_numpy(dtype=np.int64)
    targets = ordered[TARGET_COLUMN].to_numpy(dtype=np.int64)
    feat_matrix = ordered.loc[:, list(FEATURE_ORDER)].to_numpy(dtype=np.float64)

    for i in range(len(ordered)):
        feat_tokens = [
            "NaN" if np.isnan(val) else f"{(0.0 if val == 0.0 else val):.10g}"
            for val in feat_matrix[i]
        ]
        line = f"{ids[i]},{int(times[i])},{int(targets[i])}," + ",".join(feat_tokens) + "\n"
        hasher.update(line.encode("utf-8"))

    return hasher.hexdigest()


def build_time_series_cv(
    y_train: np.ndarray,
    train_times: np.ndarray,
    *,
    n_splits: int = 4,
    gap: int = 0,
    min_fold_positives: int = 5,
    strict_min_positives: bool = True,
) -> tuple[TimeSeriesSplit, list[FoldAudit]]:
    """Create a TimeSeriesSplit over the training window and audit every fold."""
    if len(y_train) != len(train_times):
        raise DataValidationError("y_train and train_times must have identical lengths.")
    if n_splits < 2:
        raise DataValidationError(f"n_splits must be >= 2, got {n_splits}.")
    if gap < 0:
        raise DataValidationError(f"gap must be >= 0, got {gap}.")

    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    audits: list[FoldAudit] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(y_train)):
        tr_t = train_times[tr_idx]
        va_t = train_times[va_idx]
        if int(tr_t.max()) > int(va_t.min()):
            raise DataValidationError(
                f"Chronological violation in CV fold {fold_idx}: "
                f"max(train_time)={int(tr_t.max())} > min(val_time)={int(va_t.min())}."
            )

        tr_pos = int(y_train[tr_idx].sum())
        va_pos = int(y_train[va_idx].sum())
        tr_rows = int(len(tr_idx))
        va_rows = int(len(va_idx))

        if tr_pos == 0 or tr_pos == tr_rows:
            raise DataValidationError(
                f"CV fold {fold_idx} training split has a single class (pos={tr_pos}/{tr_rows})."
            )
        if va_pos < min_fold_positives:
            msg = (
                f"CV fold {fold_idx} validation split has only {va_pos} positive event(s) "
                f"(minimum required: {min_fold_positives})."
            )
            if strict_min_positives:
                raise DataValidationError(msg)
            logger.warning(msg)

        audits.append(
            FoldAudit(
                fold=fold_idx,
                train_rows=tr_rows,
                val_rows=va_rows,
                train_positives=tr_pos,
                val_positives=va_pos,
                train_positive_rate=float(tr_pos / tr_rows) if tr_rows else 0.0,
                val_positive_rate=float(va_pos / va_rows) if va_rows else 0.0,
                train_start_utc=_epoch_ms_to_iso(int(tr_t.min())),
                train_end_utc=_epoch_ms_to_iso(int(tr_t.max())),
                val_start_utc=_epoch_ms_to_iso(int(va_t.min())),
                val_end_utc=_epoch_ms_to_iso(int(va_t.max())),
            )
        )

    return splitter, audits


def compute_feature_stats(X_train: np.ndarray) -> dict[str, dict[str, Any]]:
    """Compute quantile, summary, and missingness stats strictly from the training split."""
    if X_train.ndim != 2 or X_train.shape[1] != len(FEATURE_ORDER):
        raise DataValidationError(
            f"Expected X_train shape (n, {len(FEATURE_ORDER)}), got {X_train.shape}."
        )

    n_rows = int(X_train.shape[0])
    stats: dict[str, dict[str, Any]] = {}

    for idx, name in enumerate(FEATURE_ORDER):
        col = X_train[:, idx]
        spec = FEATURE_SPECS[name]
        missing_count = int(np.isnan(col).sum())
        missing_rate = float(missing_count / n_rows) if n_rows > 0 else 0.0
        finite_vals = col[~np.isnan(col)]

        if finite_vals.size == 0:
            quantiles: dict[str, float | None] = {
                "min": None,
                "max": None,
                "p01": None,
                "p05": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "mean": None,
                "std": None,
            }
            all_missing = True
        else:
            p01, p05, p50, p95, p99 = np.percentile(finite_vals, [1, 5, 50, 95, 99])
            quantiles = {
                "min": float(np.min(finite_vals)),
                "max": float(np.max(finite_vals)),
                "p01": float(p01),
                "p05": float(p05),
                "p50": float(p50),
                "p95": float(p95),
                "p99": float(p99),
                "mean": float(np.mean(finite_vals)),
                "std": float(np.std(finite_vals)),
            }
            all_missing = False

        stats[name] = {
            **quantiles,
            "missing_count": missing_count,
            "missing_rate": missing_rate,
            "all_missing": all_missing,
            "label": spec["label"],
            "unit": spec["unit"],
            "description": spec["description"],
            "nullable": spec["nullable"],
            "physical_min": spec["physical_min"],
            "physical_max": spec["physical_max"],
            "step": spec["step"],
        }

    return stats


def _safe_stat(values: np.ndarray, fn: Any) -> float | None:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    return float(fn(valid))


def compute_drift_report(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    quality_report: DataQualityReport | dict[str, Any],
) -> dict[str, Any]:
    """Compare class balance, missingness, and feature distributions across train vs test."""
    qr_dict = (
        quality_report.to_dict()
        if isinstance(quality_report, DataQualityReport)
        else dict(quality_report)
    )
    train_pos_rate = float(y_train.mean()) if len(y_train) else 0.0
    test_pos_rate = float(y_test.mean()) if len(y_test) else 0.0

    features_drift: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(FEATURE_ORDER):
        tr_col = X_train[:, idx]
        te_col = X_test[:, idx]

        tr_miss = float(np.isnan(tr_col).mean()) if len(tr_col) else 0.0
        te_miss = float(np.isnan(te_col).mean()) if len(te_col) else 0.0
        tr_med = _safe_stat(tr_col, np.median)
        te_med = _safe_stat(te_col, np.median)
        tr_mean = _safe_stat(tr_col, np.mean)
        te_mean = _safe_stat(te_col, np.mean)

        median_shift = (
            float(te_med - tr_med)
            if (tr_med is not None and te_med is not None)
            else None
        )

        features_drift[name] = {
            "train_missing_rate": tr_miss,
            "test_missing_rate": te_miss,
            "missing_rate_delta": float(te_miss - tr_miss),
            "train_median": tr_med,
            "test_median": te_med,
            "median_shift": median_shift,
            "train_mean": tr_mean,
            "test_mean": te_mean,
        }

    return {
        "train_positive_rate": train_pos_rate,
        "test_positive_rate": test_pos_rate,
        "positive_rate_delta": float(test_pos_rate - train_pos_rate),
        "features": features_drift,
        "quality_flags": {
            "negative_depth_count": int(qr_dict.get("negative_depth_count", 0)),
            "null_island_count": int(qr_dict.get("null_island_count", 0)),
            "zero_nst_count": int(qr_dict.get("zero_nst_count", 0)),
            "duplicate_timestamp_rows": int(qr_dict.get("duplicate_timestamp_rows", 0)),
        },
    }


def split_chronologically(
    cleaned_df: pd.DataFrame,
    quality_report: DataQualityReport,
    *,
    test_split_ratio: float = 0.20,
    cv_n_splits: int = 4,
    cv_gap: int = 0,
    min_fold_positives: int = 5,
    strict_min_positives: bool = True,
) -> DatasetBundle:
    """Split cleaned data into oldest (1-r) train and newest r test arrays."""
    if not (0.0 < test_split_ratio < 1.0):
        raise DataValidationError(
            f"test_split_ratio must be strictly between 0 and 1, got {test_split_ratio}."
        )

    ordered = cleaned_df.sort_values(
        [ORDER_TIME_COLUMN, EVENT_ID_COLUMN], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)

    n_total = len(ordered)
    split_idx = int(math.floor(n_total * (1.0 - test_split_ratio)))
    if split_idx <= 0 or split_idx >= n_total:
        raise DataValidationError(
            f"Invalid split index {split_idx} for {n_total} rows and ratio {test_split_ratio}."
        )

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()

    train_ids = train_df[EVENT_ID_COLUMN].astype(str).to_numpy()
    test_ids = test_df[EVENT_ID_COLUMN].astype(str).to_numpy()
    overlapping_ids = set(train_ids).intersection(set(test_ids))
    if overlapping_ids:
        raise DataValidationError(
            f"Event ID overlap across train/test split detected: {len(overlapping_ids)} ID(s)."
        )

    train_times = train_df[ORDER_TIME_COLUMN].to_numpy(dtype=np.int64, copy=True)
    test_times = test_df[ORDER_TIME_COLUMN].to_numpy(dtype=np.int64, copy=True)

    max_train_time = int(train_times.max())
    min_test_time = int(test_times.min())
    if max_train_time > min_test_time:
        raise DataValidationError(
            f"Chronological split violation: max(train_time)={max_train_time} > "
            f"min(test_time)={min_test_time}."
        )
    boundary_timestamp_overlap = max_train_time == min_test_time
    if boundary_timestamp_overlap:
        logger.warning(
            "Train/test split boundary shares identical timestamp %s; "
            "tie broken deterministically by event ID.",
            _epoch_ms_to_iso(max_train_time),
        )

    X_train, y_train = extract_feature_target_arrays(train_df)
    X_test, y_test = extract_feature_target_arrays(test_df)

    cv_splitter, fold_audits = build_time_series_cv(
        y_train,
        train_times,
        n_splits=cv_n_splits,
        gap=cv_gap,
        min_fold_positives=min_fold_positives,
        strict_min_positives=strict_min_positives,
    )

    dataset_sha256 = compute_dataset_sha256(ordered)
    feature_stats = compute_feature_stats(X_train)
    drift_report = compute_drift_report(X_train, y_train, X_test, y_test, quality_report)

    train_pos = int(y_train.sum())
    test_pos = int(y_test.sum())
    split_summary = {
        "total_rows": int(n_total),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "test_split_ratio_target": float(test_split_ratio),
        "test_split_ratio_actual": float(len(y_test) / n_total),
        "train_positives": train_pos,
        "train_negatives": int(len(y_train) - train_pos),
        "train_base_rate": float(train_pos / len(y_train)),
        "test_positives": test_pos,
        "test_negatives": int(len(y_test) - test_pos),
        "test_base_rate": float(test_pos / len(y_test)),
        "train_start_utc": _epoch_ms_to_iso(int(train_times.min())),
        "train_end_utc": _epoch_ms_to_iso(max_train_time),
        "test_start_utc": _epoch_ms_to_iso(min_test_time),
        "test_end_utc": _epoch_ms_to_iso(int(test_times.max())),
        "boundary_timestamp_overlap": boundary_timestamp_overlap,
        "cv_n_splits": int(cv_n_splits),
        "cv_gap": int(cv_gap),
        "fold_audits": [audit.to_dict() for audit in fold_audits],
    }

    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_times=train_times,
        test_times=test_times,
        train_ids=train_ids,
        test_ids=test_ids,
        feature_order=FEATURE_ORDER,
        cv_splitter=cv_splitter,
        fold_audits=fold_audits,
        dataset_sha256=dataset_sha256,
        split_summary=split_summary,
        feature_stats=feature_stats,
        drift_report=drift_report,
        quality_report=quality_report.to_dict(),
    )


def load_and_prepare_dataset(
    settings: TrainSettings | None = None,
    *,
    refresh_cache: bool = False,
    strict_target_check: bool = True,
    strict_min_positives: bool = True,
) -> DatasetBundle:
    """Run the full M1 data stage: read-only load -> validate -> chronological split."""
    cfg = settings or TrainSettings.from_env()
    raw_df = load_earthquakes_from_db(
        cfg.database_url,
        table_name=cfg.db_table_name,
        cache_path=cfg.cache_path,
        refresh_cache=refresh_cache,
        timeout_seconds=cfg.db_timeout_seconds,
        max_retries=cfg.db_max_retries,
    )
    cleaned_df, quality_report = validate_and_clean(
        raw_df,
        strict_target_check=strict_target_check,
    )
    return split_chronologically(
        cleaned_df,
        quality_report,
        test_split_ratio=cfg.test_split_ratio,
        cv_n_splits=cfg.cv_n_splits,
        cv_gap=cfg.cv_gap,
        min_fold_positives=cfg.min_fold_positives,
        strict_min_positives=strict_min_positives,
    )


def plot_temporal_drift_missingness(
    bundle: DatasetBundle,
    output_path: Path | str,
    *,
    n_bins: int = 6,
) -> Path:
    """Render train-vs-test sensor missingness and temporal positive-rate drift PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    nullable_cols = [col for col in FEATURE_ORDER if col in NULLABLE_FEATURES]
    tr_miss = [
        bundle.drift_report["features"][col]["train_missing_rate"] * 100.0
        for col in nullable_cols
    ]
    te_miss = [
        bundle.drift_report["features"][col]["test_missing_rate"] * 100.0
        for col in nullable_cols
    ]

    all_y = np.concatenate([bundle.y_train, bundle.y_test])
    n_total = len(all_y)
    bins = max(2, min(n_bins, n_total))
    edges = np.linspace(0, n_total, bins + 1, dtype=int)
    bin_rates: list[float] = []
    bin_labels: list[str] = []
    for i in range(bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        segment = all_y[lo:hi]
        bin_rates.append(float(segment.mean() * 100.0) if segment.size else 0.0)
        bin_labels.append(f"B{i + 1}")

    split_pos_x = (len(bundle.y_train) / n_total) * bins - 0.5

    style = {
        "figure.facecolor": "#020617",
        "axes.facecolor": "#0f172a",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e293b",
    }

    with plt.rc_context(style):
        fig, (ax_miss, ax_rate) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
        x = np.arange(len(nullable_cols))
        width = 0.36

        ax_miss.bar(x - width / 2, tr_miss, width, label="Train (80%)", color="#14b8a6")
        ax_miss.bar(x + width / 2, te_miss, width, label="Test (20%)", color="#f59e0b")
        ax_miss.set_xticks(x)
        ax_miss.set_xticklabels(nullable_cols)
        ax_miss.set_ylabel("Missing Values (%)")
        ax_miss.set_title("Sensor Missingness: Train vs Test")
        ax_miss.grid(axis="y", alpha=0.5)
        ax_miss.legend(frameon=False)

        bx = np.arange(bins)
        ax_rate.plot(bx, bin_rates, marker="o", linewidth=2.2, color="#ef4444", label="Positive Rate")
        ax_rate.axvline(
            split_pos_x,
            color="#14b8a6",
            linestyle="--",
            linewidth=1.6,
            label="Train/Test Split",
        )
        ax_rate.set_xticks(bx)
        ax_rate.set_xticklabels(bin_labels)
        ax_rate.set_ylabel("Significant Quakes (%)")
        ax_rate.set_xlabel("Chronological Bins (Oldest -> Newest)")
        ax_rate.set_title("Temporal Target Rate Drift")
        ax_rate.grid(axis="y", alpha=0.5)
        ax_rate.legend(frameon=False)

        fig.suptitle(
            "Earthquake Severity Dataset — Temporal Drift & Missingness Audit",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(dest, facecolor=fig.get_facecolor())
        plt.close(fig)
    return dest
