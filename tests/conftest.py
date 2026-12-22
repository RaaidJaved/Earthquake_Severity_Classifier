"""Shared pytest fixtures modeling Project 1's earthquake telemetry profile.

Reused across M1 (data), M2 (modeling), M3 (tracking), and M4 (API) tests so
the entire suite runs 100% offline with zero external database dependencies.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    BANNED_LEAKAGE_COLUMNS,
    DEFAULT_DB_TABLE,
    SIGNIFICANT_MAG_THRESHOLD,
    SQL_ALLOWED_COLUMNS,
)
from src.data.splitter import DatasetBundle, split_chronologically
from src.data.validation import validate_and_clean


def make_synthetic_earthquakes_df(
    n_rows: int = 1600,
    *,
    seed: int = 42,
    positive_rate: float = 0.035,
    include_aftershock_clusters: bool = True,
    inject_missing: bool = True,
    inject_negative_depth: bool = True,
    inject_duplicate_timestamps: bool = True,
) -> pd.DataFrame:
    """Generate a realistic imbalanced seismic telemetry DataFrame.

    Follows the exact `SQL_ALLOWED_COLUMNS` schema from Project 1's
    `earthquakes` table, including:
    - Natural severe class imbalance (~3.5% significant events so 4-fold CV
      reliably contains >= 5 positives per validation fold)
    - Clustered aftershock bursts in time
    - Valid negative hypocenter depths (above sea level)
    - Sparse NaN sensor telemetry (`nst`, `gap`, `dmin`, `rms`)
    - Deterministic duplicate timestamp ties
    - Detectable telemetry signal separating minor vs significant events
      so downstream modeling tests (M2) reliably beat the base rate
    """
    rng = np.random.default_rng(seed)

    base_epoch_ms = 1_791_188_701_000  # ~2026-10-05 UTC
    span_ms = 30 * 24 * 3600 * 1000
    raw_times = np.sort(rng.integers(base_epoch_ms, base_epoch_ms + span_ms, size=n_rows))

    # Stratify positives gently across chronological chunks so TimeSeriesSplit
    # folds remain populated even on compact test fixtures.
    y = np.zeros(n_rows, dtype=np.int64)
    n_chunks = 8
    chunk_edges = np.linspace(0, n_rows, n_chunks + 1, dtype=int)
    pos_per_chunk = max(2, int(round((n_rows * positive_rate) / n_chunks)))
    for i in range(n_chunks):
        lo, hi = int(chunk_edges[i]), int(chunk_edges[i + 1])
        chosen = rng.choice(np.arange(lo, hi), size=min(pos_per_chunk, hi - lo), replace=False)
        y[chosen] = 1

    # Inject a small aftershock cluster immediately following the first major event.
    if include_aftershock_clusters:
        first_pos = int(np.argmax(y == 1))
        cluster_end = min(n_rows, first_pos + 6)
        for offset, idx in enumerate(range(first_pos + 1, cluster_end), start=1):
            raw_times[idx] = raw_times[first_pos] + offset * 45_000

    if inject_duplicate_timestamps and n_rows >= 20:
        raw_times[11] = raw_times[10]
        raw_times[-5] = raw_times[-6]
    raw_times = np.sort(raw_times)

    # Magnitudes strictly match `is_significant` (`>= 5.0`).
    minor_mags = rng.uniform(-0.8, 4.94, size=n_rows)
    sig_mags = rng.uniform(SIGNIFICANT_MAG_THRESHOLD, 7.6, size=n_rows)
    magnitude = np.where(y == 1, sig_mags, minor_mags).round(2)

    # Telemetry features with realistic physical ranges + learnable signal.
    depth = np.where(
        y == 1,
        rng.gamma(shape=2.6, scale=18.0, size=n_rows) + 8.0,
        rng.gamma(shape=1.5, scale=9.0, size=n_rows),
    )
    depth = np.clip(depth, 0.0, 640.0)
    if inject_negative_depth:
        neg_candidates = np.where(y == 0)[0]
        n_neg = min(25, len(neg_candidates))
        if n_neg > 0:
            neg_idx = rng.choice(neg_candidates, size=n_neg, replace=False)
            depth[neg_idx] = rng.uniform(-3.4, -0.1, size=n_neg)

    # Spatial coordinates roughly clustered along Pacific-like belts.
    latitude = np.where(
        y == 1,
        rng.normal(loc=5.0, scale=26.0, size=n_rows),
        rng.normal(loc=32.0, scale=20.0, size=n_rows),
    )
    latitude = np.clip(latitude, -75.0, 80.0)
    longitude = np.where(
        y == 1,
        rng.normal(loc=135.0, scale=35.0, size=n_rows),
        rng.normal(loc=-120.0, scale=45.0, size=n_rows),
    )
    longitude = np.clip(longitude, -179.9, 179.9)

    nst = np.where(
        y == 1,
        rng.integers(55, 290, size=n_rows),
        rng.integers(4, 70, size=n_rows),
    ).astype(np.float64)
    gap = np.where(
        y == 1,
        rng.uniform(12.0, 95.0, size=n_rows),
        rng.uniform(45.0, 340.0, size=n_rows),
    )
    dmin = np.where(
        y == 1,
        rng.exponential(scale=3.2, size=n_rows) + 0.5,
        rng.exponential(scale=0.6, size=n_rows),
    )
    dmin = np.clip(dmin, 0.0, 42.0)
    rms = np.where(
        y == 1,
        rng.uniform(0.55, 1.45, size=n_rows),
        rng.uniform(0.05, 0.90, size=n_rows),
    )

    if inject_missing and n_rows >= 50:
        nst[rng.choice(n_rows, size=max(1, n_rows // 100), replace=False)] = np.nan
        gap[rng.choice(n_rows, size=max(1, n_rows // 80), replace=False)] = np.nan
        dmin[rng.choice(n_rows, size=max(1, n_rows // 60), replace=False)] = np.nan
        rms[rng.choice(n_rows, size=max(1, n_rows // 100), replace=False)] = np.nan

    ids = np.array([f"syn{i:06d}" for i in range(n_rows)], dtype=object)

    df = pd.DataFrame(
        {
            "id": ids,
            "time_epoch": raw_times.astype(np.int64),
            "magnitude": magnitude.astype(np.float64),
            "is_significant": y.astype(np.int64),
            "depth": np.round(depth, 3),
            "latitude": np.round(latitude, 4),
            "longitude": np.round(longitude, 4),
            "nst": nst,
            "gap": np.round(gap, 2),
            "dmin": np.round(dmin, 4),
            "rms": np.round(rms, 3),
        }
    )
    return df.loc[:, list(SQL_ALLOWED_COLUMNS)].copy()


@pytest.fixture
def synthetic_raw_df() -> pd.DataFrame:
    return make_synthetic_earthquakes_df()


@pytest.fixture
def synthetic_bundle(synthetic_raw_df: pd.DataFrame) -> DatasetBundle:
    cleaned_df, report = validate_and_clean(synthetic_raw_df)
    return split_chronologically(
        cleaned_df,
        report,
        test_split_ratio=0.20,
        cv_n_splits=4,
        cv_gap=0,
        min_fold_positives=5,
        strict_min_positives=True,
    )


@pytest.fixture
def synthetic_sqlite_db(tmp_path: Path, synthetic_raw_df: pd.DataFrame) -> Path:
    """Create a temporary SQLite DB mirroring Project 1's 26-column schema."""
    db_dir = tmp_path / "space dir"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / "earthquakes.db"

    full_df = synthetic_raw_df.copy()
    full_df["place"] = "Synthetic Region"
    full_df["event_time"] = pd.to_datetime(full_df["time_epoch"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    full_df["event_time_iso"] = full_df["event_time"] + " UTC"
    full_df["mag_type"] = "ml"
    full_df["alert"] = None
    full_df["felt"] = None
    full_df["tsunami"] = 0
    full_df["sig"] = (full_df["magnitude"] * 100).astype(int)
    full_df["net"] = "us"
    full_df["status"] = "reviewed"
    full_df["class_label"] = np.where(
        full_df["is_significant"] == 1, "Significant (>= 5.0)", "Minor (< 5.0)"
    )
    for col in ("nst", "gap", "dmin", "rms"):
        full_df[f"{col}_missing"] = full_df[col].isna().astype(int)

    with sqlite3.connect(db_path) as conn:
        full_df.to_sql(DEFAULT_DB_TABLE, conn, if_exists="replace", index=False)

    return db_path


@pytest.fixture
def all_banned_columns() -> list[str]:
    return sorted(BANNED_LEAKAGE_COLUMNS)
