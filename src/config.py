"""Shared constants, schema contracts, and environment-backed settings.

IMPORTANT (Vercel Hobby firewall):
This module imports ONLY Python standard library modules at import time so
the serverless inference app (`main.py` / `src/serving/`) can import schema
constants without pulling in pandas, SQLAlchemy, dotenv, or pydantic-settings.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Repository & Artifact Paths (always resolved relative to this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "clf.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
STATIC_DIR: Path = PROJECT_ROOT / "static"
CACHE_DIR: Path = PROJECT_ROOT / ".cache"

# ---------------------------------------------------------------------------
# Database Defaults (matching Project 1 conventions)
# ---------------------------------------------------------------------------
DEFAULT_DB_URL: str = "sqlite:///./earthquakes.db"
DEFAULT_DB_TABLE: str = "earthquakes"
SQL_IDENTIFIER_RE: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# ---------------------------------------------------------------------------
# Frozen ML Schema & Leakage Prevention Contract (aligned with Project 1 DB)
# ---------------------------------------------------------------------------
METADATA_SCHEMA_VERSION: str = "1.0.0"
SIGNIFICANT_MAG_THRESHOLD: float = 5.0

EVENT_ID_COLUMN: str = "id"
ORDER_TIME_COLUMN: str = "time_epoch"
TARGET_SOURCE_COLUMN: str = "magnitude"
TARGET_COLUMN: str = "is_significant"

# Exact positional order used for (n, 7) float64 NumPy matrices across
# training (M2), export (M3), and serverless inference (M4).
FEATURE_ORDER: tuple[str, ...] = (
    "depth",
    "latitude",
    "longitude",
    "nst",
    "gap",
    "dmin",
    "rms",
)

REQUIRED_FEATURES: frozenset[str] = frozenset({"depth", "latitude", "longitude"})
NULLABLE_FEATURES: frozenset[str] = frozenset({"nst", "gap", "dmin", "rms"})

# Strict SQL allowlist: SELECT only these columns from Project 1's table.
SQL_ALLOWED_COLUMNS: tuple[str, ...] = (
    EVENT_ID_COLUMN,
    ORDER_TIME_COLUMN,
    TARGET_SOURCE_COLUMN,
    TARGET_COLUMN,
    *FEATURE_ORDER,
)

# All 19 non-feature columns in Project 1's `earthquakes` table, plus common
# raw USGS aliases that could leak target or post-event information.
PROJECT1_NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "magnitude",
        "is_significant",
        "class_label",
        "mag_type",
        "alert",
        "felt",
        "tsunami",
        "sig",
        "place",
        "net",
        "status",
        "event_time",
        "event_time_iso",
        "time_epoch",
        "id",
        "nst_missing",
        "gap_missing",
        "dmin_missing",
        "rms_missing",
    }
)

UPSTREAM_LEAKAGE_ALIASES: frozenset[str] = frozenset(
    {
        "mag",
        "magType",
        "magError",
        "magNst",
        "mmi",
        "cdi",
    }
)

BANNED_LEAKAGE_COLUMNS: frozenset[str] = PROJECT1_NON_FEATURE_COLUMNS | UPSTREAM_LEAKAGE_ALIASES
BANNED_LEAKAGE_COLUMNS_LOWER: frozenset[str] = frozenset(
    col.lower() for col in BANNED_LEAKAGE_COLUMNS
)

# Feature metadata used by validation (M1) and dynamic UI sliders (M4).
# NOTE: Negative depth is physically valid (hypocenters above sea level);
# Project 1's snapshot contains 285 events with depth down to -3.41 km.
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "depth": {
        "label": "Hypocenter Depth",
        "unit": "km",
        "description": "Depth below sea level (negative values indicate above sea level).",
        "nullable": False,
        "physical_min": -10.0,
        "physical_max": 800.0,
        "step": 0.1,
    },
    "latitude": {
        "label": "Latitude",
        "unit": "deg",
        "description": "Geographic latitude in decimal degrees [-90, 90].",
        "nullable": False,
        "physical_min": -90.0,
        "physical_max": 90.0,
        "step": 0.01,
    },
    "longitude": {
        "label": "Longitude",
        "unit": "deg",
        "description": "Geographic longitude in decimal degrees [-180, 180].",
        "nullable": False,
        "physical_min": -180.0,
        "physical_max": 180.0,
        "step": 0.01,
    },
    "nst": {
        "label": "Station Count (nst)",
        "unit": "stations",
        "description": "Number of seismic stations used to determine the event location.",
        "nullable": True,
        "physical_min": 0.0,
        "physical_max": 1000.0,
        "step": 1.0,
    },
    "gap": {
        "label": "Azimuthal Gap (gap)",
        "unit": "deg",
        "description": "Largest azimuthal gap between azimuthally adjacent stations [0, 360].",
        "nullable": True,
        "physical_min": 0.0,
        "physical_max": 360.0,
        "step": 0.1,
    },
    "dmin": {
        "label": "Nearest Station Distance (dmin)",
        "unit": "deg",
        "description": "Horizontal distance from epicenter to the nearest seismic station.",
        "nullable": True,
        "physical_min": 0.0,
        "physical_max": 180.0,
        "step": 0.01,
    },
    "rms": {
        "label": "Travel-Time Residual (rms)",
        "unit": "s",
        "description": "Root-mean-square travel-time residual across reporting stations.",
        "nullable": True,
        "physical_min": 0.0,
        "physical_max": 20.0,
        "step": 0.01,
    },
}

# ---------------------------------------------------------------------------
# Frozen Runtime Artifact & Vercel Hobby Bundle Guardrails
# ---------------------------------------------------------------------------
MAX_MODEL_ARTIFACT_MB: float = 15.0
MAX_VERCEL_BUNDLE_MB: float = 250.0

INFERENCE_ALLOWED_PACKAGES: frozenset[str] = frozenset(
    {"fastapi", "pydantic", "scikit-learn", "numpy", "joblib"}
)
INFERENCE_BANNED_PACKAGES: frozenset[str] = frozenset(
    {
        "pandas",
        "optuna",
        "mlflow",
        "psycopg2",
        "psycopg2-binary",
        "sqlalchemy",
        "matplotlib",
        "uvicorn",
        "databricks-sdk",
        "python-dotenv",
        "pydantic-settings",
    }
)

# Top-level keys expected in `models/model_metadata.json` (M3 -> M4 contract).
METADATA_KEYS: tuple[str, ...] = (
    "schema_version",
    "artifact_sha256",
    "model_name",
    "mlflow_run_id",
    "trained_at_utc",
    "sklearn_version",
    "feature_order",
    "decision_threshold",
    "score_label",
    "split_summary",
    "feature_stats",
    "drift_report",
    "best_params",
    "models_comparison",
    "plot_data",
)


def validate_table_name(table_name: str) -> str:
    """Validate that a SQL table identifier matches a strict allowlist regex."""
    cleaned = table_name.strip()
    if not SQL_IDENTIFIER_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid SQL table name {table_name!r}. "
            "Only ASCII letters, digits, and underscores are allowed."
        )
    return cleaned


def _parse_optional_path(value: str | None) -> Path | None:
    if value is None or not value.strip():
        return None
    return Path(value.strip())


def _load_dotenv_if_available(env_file: Path | None = None) -> None:
    """Lazily load `.env` during training runs without failing on Vercel."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)


@dataclass(frozen=True)
class TrainSettings:
    """Validated configuration for the offline training pipeline."""

    database_url: str = DEFAULT_DB_URL
    db_table_name: str = DEFAULT_DB_TABLE
    mlflow_tracking_mode: str = "databricks"
    mlflow_tracking_uri: str = "databricks"
    mlflow_experiment_name: str = "/Users/default/earthquake-severity-classifier"
    random_seed: int = 42
    test_split_ratio: float = 0.20
    cv_n_splits: int = 4
    cv_gap: int = 0
    min_fold_positives: int = 5
    optuna_n_trials: int = 30
    cache_path: Path | None = None
    db_timeout_seconds: int = 30
    db_max_retries: int = 3

    def __post_init__(self) -> None:
        validate_table_name(self.db_table_name)
        if self.mlflow_tracking_mode not in {"databricks", "local"}:
            raise ValueError(
                f"Invalid mlflow_tracking_mode {self.mlflow_tracking_mode!r}; "
                "expected 'databricks' or 'local'."
            )
        if not (0.0 < self.test_split_ratio < 1.0):
            raise ValueError(
                f"test_split_ratio must be strictly between 0 and 1, got {self.test_split_ratio}."
            )
        if self.cv_n_splits < 2:
            raise ValueError(f"cv_n_splits must be >= 2, got {self.cv_n_splits}.")
        if self.cv_gap < 0:
            raise ValueError(f"cv_gap must be >= 0, got {self.cv_gap}.")
        if self.min_fold_positives < 1:
            raise ValueError(f"min_fold_positives must be >= 1, got {self.min_fold_positives}.")
        if self.optuna_n_trials < 1:
            raise ValueError(f"optuna_n_trials must be >= 1, got {self.optuna_n_trials}.")
        if self.db_timeout_seconds < 1:
            raise ValueError(f"db_timeout_seconds must be >= 1, got {self.db_timeout_seconds}.")
        if self.db_max_retries < 1:
            raise ValueError(f"db_max_retries must be >= 1, got {self.db_max_retries}.")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> TrainSettings:
        """Build settings from environment variables (optionally loading `.env`)."""
        _load_dotenv_if_available(env_file)
        return cls(
            database_url=os.getenv("DATABASE_URL", DEFAULT_DB_URL),
            db_table_name=os.getenv("DB_TABLE_NAME", DEFAULT_DB_TABLE),
            mlflow_tracking_mode=os.getenv("MLFLOW_TRACKING_MODE", "databricks").strip().lower(),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "databricks").strip(),
            mlflow_experiment_name=os.getenv(
                "MLFLOW_EXPERIMENT_NAME",
                "/Users/default/earthquake-severity-classifier",
            ).strip(),
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
            test_split_ratio=float(os.getenv("TEST_SPLIT_RATIO", "0.20")),
            cv_n_splits=int(os.getenv("CV_N_SPLITS", "4")),
            cv_gap=int(os.getenv("CV_GAP", "0")),
            min_fold_positives=int(os.getenv("MIN_FOLD_POSITIVES", "5")),
            optuna_n_trials=int(os.getenv("OPTUNA_N_TRIALS", "30")),
            cache_path=_parse_optional_path(os.getenv("DATA_CACHE_PATH")),
            db_timeout_seconds=int(os.getenv("DB_TIMEOUT_SECONDS", "30")),
            db_max_retries=int(os.getenv("DB_MAX_RETRIES", "3")),
        )
