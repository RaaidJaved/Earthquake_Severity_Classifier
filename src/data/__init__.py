"""Data ingestion, validation, leakage guarding, and chronological splitting."""

from src.data.db import (
    build_explicit_select_sql,
    create_readonly_engine,
    load_earthquakes_from_db,
    normalize_database_url,
    path_to_sqlite_url,
    redact_database_url,
)
from src.data.splitter import (
    DatasetBundle,
    FoldAudit,
    build_time_series_cv,
    compute_dataset_sha256,
    compute_drift_report,
    compute_feature_stats,
    load_and_prepare_dataset,
    plot_temporal_drift_missingness,
    split_chronologically,
)
from src.data.validation import (
    DataQualityReport,
    DataValidationError,
    LeakageError,
    assert_feature_matrix_safe,
    assert_no_leakage,
    extract_feature_target_arrays,
    validate_and_clean,
)

__all__ = [
    "DataQualityReport",
    "DataValidationError",
    "DatasetBundle",
    "FoldAudit",
    "LeakageError",
    "assert_feature_matrix_safe",
    "assert_no_leakage",
    "build_explicit_select_sql",
    "build_time_series_cv",
    "compute_dataset_sha256",
    "compute_drift_report",
    "compute_feature_stats",
    "create_readonly_engine",
    "extract_feature_target_arrays",
    "load_and_prepare_dataset",
    "load_earthquakes_from_db",
    "normalize_database_url",
    "path_to_sqlite_url",
    "plot_temporal_drift_missingness",
    "redact_database_url",
    "split_chronologically",
    "validate_and_clean",
]
