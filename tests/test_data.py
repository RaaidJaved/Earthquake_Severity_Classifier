"""Unit tests for M1 config, DB loader, validation, leakage guard, and splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from src.config import (
    BANNED_LEAKAGE_COLUMNS,
    DEFAULT_DB_TABLE,
    FEATURE_ORDER,
    FEATURE_SPECS,
    SQL_ALLOWED_COLUMNS,
    TrainSettings,
    validate_table_name,
)
from src.data.db import (
    build_explicit_select_sql,
    create_readonly_engine,
    load_earthquakes_from_db,
    normalize_database_url,
    path_to_sqlite_url,
    redact_database_url,
)
from src.data.splitter import (
    compute_dataset_sha256,
    compute_drift_report,
    compute_feature_stats,
    plot_temporal_drift_missingness,
    split_chronologically,
)
from src.data.validation import (
    DataValidationError,
    LeakageError,
    assert_feature_matrix_safe,
    assert_no_leakage,
    extract_feature_target_arrays,
    validate_and_clean,
)
from tests.conftest import make_synthetic_earthquakes_df


# ---------------------------------------------------------------------------
# Config & Settings Tests
# ---------------------------------------------------------------------------
def test_feature_contract_and_negative_depth_allowed() -> None:
    assert FEATURE_ORDER == ("depth", "latitude", "longitude", "nst", "gap", "dmin", "rms")
    assert len(SQL_ALLOWED_COLUMNS) == 11
    assert float(FEATURE_SPECS["depth"]["physical_min"]) < 0.0
    assert FEATURE_SPECS["depth"]["nullable"] is False
    for col in ("nst", "gap", "dmin", "rms"):
        assert FEATURE_SPECS[col]["nullable"] is True


def test_train_settings_validation() -> None:
    cfg = TrainSettings()
    assert cfg.cv_n_splits == 4
    assert cfg.test_split_ratio == 0.20

    with pytest.raises(ValueError):
        TrainSettings(test_split_ratio=1.0)
    with pytest.raises(ValueError):
        TrainSettings(cv_n_splits=1)
    with pytest.raises(ValueError):
        TrainSettings(mlflow_tracking_mode="invalid")
    with pytest.raises(ValueError):
        TrainSettings(db_table_name="earthquakes; DROP TABLE users;--")


def test_validate_table_name_rejects_sql_injection() -> None:
    assert validate_table_name("earthquakes") == "earthquakes"
    with pytest.raises(ValueError):
        validate_table_name("earthquakes WHERE 1=1")


# ---------------------------------------------------------------------------
# Database Loader & Cache Tests
# ---------------------------------------------------------------------------
def test_normalize_and_redact_database_url() -> None:
    neon_raw = "postgres://reader:supersecret@ep-demo.us-east-2.aws.neon.tech/neondb"
    normalized = normalize_database_url(neon_raw)
    assert normalized.startswith("postgresql+psycopg2://")
    assert "sslmode=require" in normalized

    redacted = redact_database_url(normalized)
    assert "supersecret" not in redacted
    assert "ep-demo.us-east-2.aws.neon.tech" in redacted

    local_pg = "postgresql://user:pass@localhost:5432/testdb"
    local_norm = normalize_database_url(local_pg)
    assert "sslmode=" not in local_norm


def test_build_explicit_select_sql_has_no_wildcard() -> None:
    sql = build_explicit_select_sql(DEFAULT_DB_TABLE)
    assert "SELECT *" not in sql
    select_part = sql.split("SELECT ", 1)[1].split(" FROM ", 1)[0]
    selected_cols = [col.strip() for col in select_part.split(",")]
    assert tuple(selected_cols) == SQL_ALLOWED_COLUMNS
    assert "ORDER BY time_epoch ASC, id ASC" in sql
    assert "alert" not in selected_cols
    assert "sig" not in selected_cols
    assert "tsunami" not in selected_cols


def test_readonly_sqlite_load_and_cache_roundtrip(
    synthetic_sqlite_db: Path,
    tmp_path: Path,
) -> None:
    db_url = path_to_sqlite_url(synthetic_sqlite_db)
    cache_file = tmp_path / ".cache" / "snapshot.csv"

    df_db = load_earthquakes_from_db(db_url, cache_path=cache_file)
    assert tuple(df_db.columns) == SQL_ALLOWED_COLUMNS
    assert len(df_db) == 1600
    assert cache_file.exists()
    assert Path(f"{cache_file}.meta.json").exists()

    # Subsequent load reads purely from cache even with an unreachable DB URL.
    df_cached = load_earthquakes_from_db(
        "sqlite:///./does_not_exist.db",
        cache_path=cache_file,
        refresh_cache=False,
    )
    assert tuple(df_cached.columns) == SQL_ALLOWED_COLUMNS
    assert len(df_cached) == len(df_db)
    assert int(df_cached["gap"].isna().sum()) == int(df_db["gap"].isna().sum())

    # Confirm read-only PRAGMA blocks mutations on SQLite sessions.
    engine = create_readonly_engine(db_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("PRAGMA query_only = ON"))
            with pytest.raises(Exception):
                conn.execute(text(f"DELETE FROM {DEFAULT_DB_TABLE}"))
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Validation & Leakage Guard Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("banned_col", sorted(BANNED_LEAKAGE_COLUMNS))
def test_every_banned_column_triggers_leakage_error(
    synthetic_raw_df: pd.DataFrame,
    banned_col: str,
) -> None:
    with pytest.raises(LeakageError):
        assert_no_leakage([*FEATURE_ORDER[:-1], banned_col])

    # Any banned non-metadata/target column injected into input DataFrame must abort.
    if banned_col not in {"id", "time_epoch", "magnitude", "is_significant"}:
        poisoned = synthetic_raw_df.copy()
        poisoned[banned_col] = 1
        with pytest.raises(LeakageError):
            validate_and_clean(poisoned)


def test_assert_no_leakage_rejects_wrong_feature_order() -> None:
    swapped = ("latitude", "depth", *FEATURE_ORDER[2:])
    with pytest.raises(LeakageError):
        assert_no_leakage(swapped)


def test_validation_preserves_negative_depth_and_sanitizes_bad_telemetry() -> None:
    df = make_synthetic_earthquakes_df(n_rows=120, seed=7)
    # Inject valid negative depth, Null-Island row, nst=0, duplicate ID, bad time,
    # bad coord, and corrupt sensor values.
    df.loc[0, "depth"] = -3.41
    df.loc[1, "latitude"] = 0.0
    df.loc[1, "longitude"] = 0.0
    df.loc[2, "nst"] = 0.0
    df.loc[3, "gap"] = 400.0
    df.loc[4, "rms"] = -1.5
    df.loc[5, "dmin"] = -0.2
    df.loc[6, "nst"] = -4.0
    df.loc[7, "time_epoch"] = np.nan
    df.loc[8, "magnitude"] = np.nan
    df.loc[9, "latitude"] = 99.0
    df.loc[10, "id"] = df.loc[11, "id"]  # duplicate ID

    cleaned, report = validate_and_clean(df)
    assert (cleaned["depth"] < 0.0).any()
    assert report.negative_depth_count >= 1
    assert report.null_island_count == 1
    assert report.zero_nst_count == 1
    assert report.dropped_null_time_count == 1
    assert report.dropped_invalid_mag_count == 1
    assert report.dropped_invalid_coord_count == 1
    assert report.dropped_duplicate_id_count == 1
    assert report.out_of_range_sanitized == {"dmin": 1, "gap": 1, "nst": 1, "rms": 1}

    X, y = extract_feature_target_arrays(cleaned)
    assert X.shape == (len(cleaned), 7)
    assert X.dtype == np.float64
    assert y.dtype == np.int64
    assert_feature_matrix_safe(X, FEATURE_ORDER)


def test_target_mismatch_raises_in_strict_mode_and_recomputes_otherwise() -> None:
    df = make_synthetic_earthquakes_df(n_rows=60, seed=11)
    df.loc[0, "magnitude"] = 5.6
    df.loc[0, "is_significant"] = 0

    with pytest.raises(DataValidationError):
        validate_and_clean(df, strict_target_check=True)

    cleaned, report = validate_and_clean(df, strict_target_check=False)
    assert report.target_mismatches_detected == 1
    assert int(cleaned.loc[cleaned["magnitude"] == 5.6, "is_significant"].iloc[0]) == 1


# ---------------------------------------------------------------------------
# Chronological Splitter, SHA-256, Stats & Drift Tests
# ---------------------------------------------------------------------------
def test_chronological_split_ordering_and_hash_invariance(synthetic_raw_df: pd.DataFrame) -> None:
    cleaned_a, report_a = validate_and_clean(synthetic_raw_df)
    shuffled = synthetic_raw_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    cleaned_b, report_b = validate_and_clean(shuffled)

    sha_a = compute_dataset_sha256(cleaned_a)
    sha_b = compute_dataset_sha256(cleaned_b)
    assert sha_a == sha_b

    bundle_a = split_chronologically(cleaned_a, report_a)
    bundle_b = split_chronologically(cleaned_b, report_b)

    assert bundle_a.dataset_sha256 == bundle_b.dataset_sha256
    assert int(bundle_a.train_times.max()) <= int(bundle_a.test_times.min())
    assert set(bundle_a.train_ids).isdisjoint(set(bundle_a.test_ids))
    assert bundle_a.X_train.shape[1] == 7
    assert bundle_a.X_test.shape[1] == 7
    assert bundle_a.X_train.dtype == np.float64
    assert len(bundle_a.fold_audits) == 4
    for audit in bundle_a.fold_audits:
        assert audit.val_positives >= 5
        assert audit.train_end_utc <= audit.val_start_utc


def test_feature_stats_are_computed_strictly_from_train(synthetic_raw_df: pd.DataFrame) -> None:
    cleaned, report = validate_and_clean(synthetic_raw_df)
    base_bundle = split_chronologically(cleaned, report)

    mutated = cleaned.copy()
    last_idx = mutated.index[-1]  # strictly inside test window
    mutated.loc[last_idx, "depth"] = 799.0
    mutated.loc[last_idx, "rms"] = 19.5
    mutated_bundle = split_chronologically(mutated, report)

    assert base_bundle.feature_stats == mutated_bundle.feature_stats


def test_compute_feature_stats_handles_all_nan_column() -> None:
    X = np.zeros((10, len(FEATURE_ORDER)), dtype=np.float64)
    X[:, FEATURE_ORDER.index("gap")] = np.nan
    stats = compute_feature_stats(X)
    assert stats["gap"]["all_missing"] is True
    assert stats["gap"]["p50"] is None
    assert stats["gap"]["missing_rate"] == 1.0


def test_drift_report_and_plot_generation(synthetic_raw_df: pd.DataFrame, tmp_path: Path) -> None:
    cleaned, report = validate_and_clean(synthetic_raw_df)
    bundle = split_chronologically(cleaned, report)

    drift = compute_drift_report(
        bundle.X_train,
        bundle.y_train,
        bundle.X_test,
        bundle.y_test,
        report,
    )
    assert "train_positive_rate" in drift
    assert "test_positive_rate" in drift
    assert set(drift["features"].keys()) == set(FEATURE_ORDER)

    out_png = tmp_path / "temporal_drift_missingness.png"
    result = plot_temporal_drift_missingness(bundle, out_png)
    assert result == out_png
    assert out_png.exists()
    assert out_png.stat().st_size > 10_000
