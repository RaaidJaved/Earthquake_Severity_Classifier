"""Schema validation, leakage prevention guards, and data-quality auditing."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.config import (
    BANNED_LEAKAGE_COLUMNS_LOWER,
    EVENT_ID_COLUMN,
    FEATURE_ORDER,
    FEATURE_SPECS,
    NULLABLE_FEATURES,
    ORDER_TIME_COLUMN,
    REQUIRED_FEATURES,
    SIGNIFICANT_MAG_THRESHOLD,
    SQL_ALLOWED_COLUMNS,
    TARGET_COLUMN,
    TARGET_SOURCE_COLUMN,
)

logger = logging.getLogger(__name__)

_NON_FEATURE_ALLOWED: frozenset[str] = frozenset(
    {EVENT_ID_COLUMN, ORDER_TIME_COLUMN, TARGET_SOURCE_COLUMN, TARGET_COLUMN}
)


class LeakageError(ValueError):
    """Raised when banned target-derived or post-event columns reach feature space."""


class DataValidationError(ValueError):
    """Raised when incoming earthquake telemetry violates required schema invariants."""


@dataclass
class DataQualityReport:
    """Audit summary emitted during validation and cleaning."""

    initial_row_count: int
    dropped_null_time_count: int
    dropped_duplicate_id_count: int
    dropped_invalid_mag_count: int
    dropped_invalid_coord_count: int
    dropped_nonfinite_required_count: int
    final_row_count: int
    significant_count: int
    minor_count: int
    positive_rate: float
    target_mismatches_detected: int
    duplicate_timestamp_rows: int
    negative_depth_count: int
    null_island_count: int
    zero_nst_count: int
    out_of_range_sanitized: dict[str, int]
    missing_counts: dict[str, int]
    missing_rates: dict[str, float]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Assert feature columns contain zero banned columns and match FEATURE_ORDER exactly."""
    col_list = list(columns)
    banned_hits = [col for col in col_list if col.lower() in BANNED_LEAKAGE_COLUMNS_LOWER]
    if banned_hits:
        raise LeakageError(
            f"Leakage detected! Banned column(s) present in feature set: {banned_hits}"
        )

    extras = [col for col in col_list if col not in FEATURE_ORDER]
    if extras:
        raise LeakageError(
            f"Unexpected non-allowlisted feature column(s): {extras}. "
            f"Allowed features: {FEATURE_ORDER}"
        )

    if tuple(col_list) != FEATURE_ORDER:
        raise LeakageError(
            f"Feature columns must match exact FEATURE_ORDER {FEATURE_ORDER}, "
            f"got {tuple(col_list)}."
        )


def assert_feature_matrix_safe(
    X: np.ndarray,
    column_names: Sequence[str] | None = None,
) -> None:
    """Validate that a feature matrix is `(n, 7)` float64 with no inf or illegal NaNs."""
    if column_names is not None:
        assert_no_leakage(column_names)

    if not isinstance(X, np.ndarray):
        raise DataValidationError(f"Feature matrix must be a numpy.ndarray, got {type(X).__name__}.")
    if X.ndim != 2 or X.shape[1] != len(FEATURE_ORDER):
        raise DataValidationError(
            f"Feature matrix must have shape (n, {len(FEATURE_ORDER)}), got {X.shape}."
        )
    if X.dtype != np.float64:
        raise DataValidationError(f"Feature matrix dtype must be float64, got {X.dtype}.")
    if np.isinf(X).any():
        raise DataValidationError("Feature matrix contains +/-inf values.")

    for idx, name in enumerate(FEATURE_ORDER):
        if name in REQUIRED_FEATURES and np.isnan(X[:, idx]).any():
            raise DataValidationError(f"Required feature '{name}' contains NaN values.")


def _check_input_columns(df: pd.DataFrame) -> None:
    col_list = list(df.columns)
    forbidden_extras = [
        col
        for col in col_list
        if col not in _NON_FEATURE_ALLOWED and col.lower() in BANNED_LEAKAGE_COLUMNS_LOWER
    ]
    if forbidden_extras:
        raise LeakageError(
            f"Banned leakage column(s) found in input DataFrame: {forbidden_extras}"
        )

    missing = [col for col in SQL_ALLOWED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(f"Input DataFrame is missing required columns: {missing}")

    unexpected = [col for col in col_list if col not in SQL_ALLOWED_COLUMNS]
    if unexpected:
        raise LeakageError(
            f"Unexpected non-allowlisted column(s) found in input DataFrame: {unexpected}"
        )


def validate_and_clean(
    raw_df: pd.DataFrame,
    *,
    strict_target_check: bool = True,
    min_rows: int = 20,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate schema, check target parity, sanitize sensor anomalies, and audit quality."""
    _check_input_columns(raw_df)
    initial_row_count = int(len(raw_df))
    if initial_row_count == 0:
        raise DataValidationError("Input earthquake DataFrame is empty.")

    df = raw_df.loc[:, list(SQL_ALLOWED_COLUMNS)].copy()
    valid_id_mask = df[EVENT_ID_COLUMN].notna()
    df = df.loc[valid_id_mask].copy()
    df[EVENT_ID_COLUMN] = df[EVENT_ID_COLUMN].astype(str).str.strip()
    df = df.loc[df[EVENT_ID_COLUMN] != ""].copy()

    # Coerce numeric columns cleanly so strings/objects cannot slip into float64 arrays.
    for col in (ORDER_TIME_COLUMN, TARGET_SOURCE_COLUMN, TARGET_COLUMN, *FEATURE_ORDER):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 1. Drop records missing a finite timestamp (cannot split chronologically without it).
    valid_time_mask = df[ORDER_TIME_COLUMN].notna() & np.isfinite(df[ORDER_TIME_COLUMN].to_numpy(dtype=np.float64))
    dropped_null_time_count = int((~valid_time_mask).sum())
    df = df.loc[valid_time_mask].copy()
    df[ORDER_TIME_COLUMN] = df[ORDER_TIME_COLUMN].astype(np.int64)

    # 2. Sort deterministically then deduplicate by event ID (keep latest row on conflict).
    df = df.sort_values([ORDER_TIME_COLUMN, EVENT_ID_COLUMN], ascending=[True, True], kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=[EVENT_ID_COLUMN], keep="last").copy()
    dropped_duplicate_id_count = int(before_dedup - len(df))

    # 3. Drop invalid / missing ground-truth magnitude.
    mag_vals = df[TARGET_SOURCE_COLUMN].to_numpy(dtype=np.float64)
    valid_mag_mask = np.isfinite(mag_vals)
    dropped_invalid_mag_count = int((~valid_mag_mask).sum())
    df = df.loc[valid_mag_mask].copy()

    # 4. Cross-check `is_significant` against `magnitude >= 5.0`.
    derived_target = (df[TARGET_SOURCE_COLUMN].to_numpy(dtype=np.float64) >= SIGNIFICANT_MAG_THRESHOLD).astype(
        np.int64
    )
    existing_target = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    valid_existing = np.isfinite(existing_target)
    mismatch_mask = (~valid_existing) | (existing_target != derived_target)
    target_mismatches_detected = int(mismatch_mask.sum())

    warnings: list[str] = []
    if target_mismatches_detected > 0:
        msg = (
            f"Detected {target_mismatches_detected} mismatch(es) between "
            f"'{TARGET_COLUMN}' and '{TARGET_SOURCE_COLUMN} >= {SIGNIFICANT_MAG_THRESHOLD}'."
        )
        if strict_target_check:
            raise DataValidationError(msg)
        warnings.append(msg + " Recomputed target from magnitude.")
    df[TARGET_COLUMN] = derived_target

    # 5. Drop rows with missing/non-finite required features (`depth`, `latitude`, `longitude`).
    req_finite = np.ones(len(df), dtype=bool)
    for col in REQUIRED_FEATURES:
        req_finite &= np.isfinite(df[col].to_numpy(dtype=np.float64))
    dropped_nonfinite_required_count = int((~req_finite).sum())
    df = df.loc[req_finite].copy()

    # 6. Validate physical coordinate and depth bounds (negative depth IS valid!).
    coord_valid = np.ones(len(df), dtype=bool)
    for col in ("latitude", "longitude", "depth"):
        spec = FEATURE_SPECS[col]
        vals = df[col].to_numpy(dtype=np.float64)
        coord_valid &= (vals >= float(spec["physical_min"])) & (vals <= float(spec["physical_max"]))
    dropped_invalid_coord_count = int((~coord_valid).sum())
    df = df.loc[coord_valid].copy()

    # 7. Cast nullable telemetry to float64, convert +/-inf and corrupt bounds to NaN.
    out_of_range_sanitized: dict[str, int] = {}
    for col in sorted(NULLABLE_FEATURES):
        vals = df[col].to_numpy(dtype=np.float64, copy=True)
        inf_mask = np.isinf(vals)
        spec = FEATURE_SPECS[col]
        low = float(spec["physical_min"])
        high = float(spec["physical_max"])
        finite_mask = np.isfinite(vals)
        oob_mask = finite_mask & ((vals < low) | (vals > high))
        sanitized_count = int((inf_mask | oob_mask).sum())
        out_of_range_sanitized[col] = sanitized_count
        if sanitized_count > 0:
            vals[inf_mask | oob_mask] = np.nan
            warnings.append(
                f"Sanitized {sanitized_count} out-of-range/infinite value(s) in '{col}' to NaN."
            )
        df[col] = vals

    # Ensure required features are strict float64 too.
    for col in REQUIRED_FEATURES:
        df[col] = df[col].astype(np.float64)

    # Final deterministic chronological sort.
    df = df.sort_values(
        [ORDER_TIME_COLUMN, EVENT_ID_COLUMN], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)

    final_row_count = int(len(df))
    if final_row_count < min_rows:
        raise DataValidationError(
            f"Only {final_row_count} valid rows remain after cleaning (minimum required: {min_rows})."
        )

    significant_count = int(df[TARGET_COLUMN].sum())
    minor_count = final_row_count - significant_count
    positive_rate = float(significant_count / final_row_count) if final_row_count > 0 else 0.0

    duplicate_timestamp_rows = int(final_row_count - df[ORDER_TIME_COLUMN].nunique())
    negative_depth_count = int((df["depth"] < 0.0).sum())
    null_island_count = int(((df["latitude"] == 0.0) & (df["longitude"] == 0.0)).sum())
    zero_nst_count = int((df["nst"] == 0.0).sum())

    if duplicate_timestamp_rows > 0:
        warnings.append(
            f"Found {duplicate_timestamp_rows} duplicate timestamp row(s); "
            f"ordered deterministically by ({ORDER_TIME_COLUMN}, {EVENT_ID_COLUMN})."
        )
    if negative_depth_count > 0:
        warnings.append(
            f"Retained {negative_depth_count} valid above-sea-level hypocenter(s) with depth < 0 km."
        )
    if null_island_count > 0:
        warnings.append(
            f"Detected {null_island_count} event(s) at (latitude=0, longitude=0); "
            "audit Project 1 ETL coordinate fallback."
        )
    if zero_nst_count > 0:
        warnings.append(
            f"Detected {zero_nst_count} event(s) with nst == 0 (check upstream station telemetry)."
        )
    if significant_count == 0 or minor_count == 0:
        warnings.append("Dataset contains only a single target class after validation.")

    missing_counts = {col: int(df[col].isna().sum()) for col in FEATURE_ORDER}
    missing_rates = {
        col: float(missing_counts[col] / final_row_count) if final_row_count > 0 else 0.0
        for col in FEATURE_ORDER
    }

    report = DataQualityReport(
        initial_row_count=initial_row_count,
        dropped_null_time_count=dropped_null_time_count,
        dropped_duplicate_id_count=dropped_duplicate_id_count,
        dropped_invalid_mag_count=dropped_invalid_mag_count,
        dropped_invalid_coord_count=dropped_invalid_coord_count,
        dropped_nonfinite_required_count=dropped_nonfinite_required_count,
        final_row_count=final_row_count,
        significant_count=significant_count,
        minor_count=minor_count,
        positive_rate=positive_rate,
        target_mismatches_detected=target_mismatches_detected,
        duplicate_timestamp_rows=duplicate_timestamp_rows,
        negative_depth_count=negative_depth_count,
        null_island_count=null_island_count,
        zero_nst_count=zero_nst_count,
        out_of_range_sanitized=out_of_range_sanitized,
        missing_counts=missing_counts,
        missing_rates=missing_rates,
        warnings=warnings,
    )

    logger.info(
        "Validated %d/%d rows | pos=%d (%.2f%%) | neg_depth=%d | null_island=%d | dup_ts=%d",
        final_row_count,
        initial_row_count,
        significant_count,
        positive_rate * 100.0,
        negative_depth_count,
        null_island_count,
        duplicate_timestamp_rows,
    )
    return df, report


def extract_feature_target_arrays(
    cleaned_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract leak-free `(n, 7)` float64 feature matrix and `int64` target vector."""
    feature_cols = list(FEATURE_ORDER)
    assert_no_leakage(feature_cols)

    missing = [col for col in (*feature_cols, TARGET_COLUMN) if col not in cleaned_df.columns]
    if missing:
        raise DataValidationError(f"Cleaned DataFrame is missing columns: {missing}")

    X = cleaned_df.loc[:, feature_cols].to_numpy(dtype=np.float64, copy=True)
    y = cleaned_df[TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)
    assert_feature_matrix_safe(X, feature_cols)
    return X, y
