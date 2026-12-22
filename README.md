# Earthquake Severity Classifier

Automated, tracked scikit-learn ML pipeline and serverless FastAPI inference app that classifies whether a seismic event is **significant (`magnitude >= 5.0`)** using only spatial and station-telemetry clues—without seeing magnitude or post-event columns—while prioritizing recall over false alarms via **PR-AUC** tuning and **F2-Score** threshold selection.

## Project Status (Sequential Relay)

| Stage | Owner Scope | Status |
| :--- | :--- | :--- |
| **M1 — Data Pipeline, Leakage Guard & CI** | `src/config.py`, `src/data/`, `tests/conftest.py`, `tests/test_data.py`, `.github/workflows/ci.yml` | Complete (Gate 1 passed on local snapshot) |
| **M2 — Modeling, Optuna HPO & F2 Thresholding** | `src/modeling/`, `tests/test_modeling.py` | Next |
| **M3 — Evaluation, Databricks MLflow & Export** | `src/tracking/`, `train.py`, `tests/test_tracking.py` | Pending |
| **M4 — FastAPI App, Interactive UI & Vercel Deploy** | `src/serving/`, `main.py`, `static/`, `tests/test_api.py` | Pending |

## Architecture Overview

```mermaid
flowchart LR
    DB["Project 1 Cloud SQL (Neon PostgreSQL / SQLite)"] --> D["M1: src/data (Allowlist, Guard, 80/20 Split)"]
    D --> M["M2: src/modeling (LR vs HGB, Optuna, F2 Cutoff)"]
    M --> T["M3: src/tracking (Eval, Databricks MLflow, Export)"]
    T --> ART["models/clf.joblib + model_metadata.json"]
    ART --> S["M4: main.py + static/ (Vercel Hobby < 250 MB)"]
```

### Vercel Hobby Dependency Firewall
- `src/config.py` imports **only Python standard library modules** at import time so inference never pulls in training dependencies.
- `requirements.txt` contains strictly inference-only packages (`fastapi`, `pydantic`, `scikit-learn`, `numpy`, `joblib`) pinned identically to `requirements-train.txt`.
- GitHub Actions CI enforces both the package allowlist and an unzipped bundle size limit strictly below **250 MB**.

## Data Contract & Project 1 Schema Mapping

Source table: `earthquakes` (read via `DATABASE_URL`, with automatic `sslmode=require` on remote PostgreSQL and read-only session transactions).

| Role | Project 1 Column | Handling |
| :--- | :--- | :--- |
| Feature 0 | `depth` (`FLOAT`) | Required, km; **negative values allowed** (`-10.0` to `800.0`, above-sea-level hypocenters) |
| Feature 1 | `latitude` (`FLOAT`) | Required, `[-90, 90]` |
| Feature 2 | `longitude` (`FLOAT`) | Required, `[-180, 180]` |
| Feature 3 | `nst` (`INTEGER -> float64`) | Nullable, `[0, 1000]`; cast to `float64` so `NaN` propagates safely |
| Feature 4 | `gap` (`FLOAT`) | Nullable, `[0, 360]` |
| Feature 5 | `dmin` (`FLOAT`) | Nullable, `[0, 180]` |
| Feature 6 | `rms` (`FLOAT`) | Nullable, `[0, 20]` |
| Target source | `magnitude` (`FLOAT`) | Read strictly to verify `is_significant == (magnitude >= 5.0)`, then dropped |
| Target | `is_significant` (`INTEGER`) | Binary label (`1` if `magnitude >= 5.0`, else `0`) |
| Ordering keys | `time_epoch` (`BIGINT`), `id` (`VARCHAR(64)`) | Deterministic sort `ORDER BY time_epoch ASC, id ASC` and deduplication, then dropped |

**Banned leakage columns (25 guarded):** All 19 non-feature columns from Project 1 (`magnitude`, `is_significant`, `class_label`, `mag_type`, `alert`, `felt`, `tsunami`, `sig`, `place`, `net`, `status`, `event_time`, `event_time_iso`, `time_epoch`, `id`, `nst_missing`, `gap_missing`, `dmin_missing`, `rms_missing`) plus 6 upstream USGS aliases (`mag`, `magType`, `magError`, `magNst`, `mmi`, `cdi`).

## Cross-Team Handoff Contracts

1. **M1 -> M2/M3 (`DatasetBundle`):** `X_train`, `X_test` (`(n, 7)` `float64` NumPy arrays in `FEATURE_ORDER`), `y_train`, `y_test` (`int64`), `train_times`, `test_times`, `train_ids`, `test_ids`, `cv_splitter` (`TimeSeriesSplit`), `fold_audits`, `dataset_sha256`, `split_summary`, `feature_stats` (train-only quantiles & missingness), `drift_report`, and `quality_report`.
2. **M3 -> M4 (`models/model_metadata.json`):** Required top-level keys frozen in `src/config.py` (`METADATA_KEYS`), including uncalibrated `score_label` ("Model Risk Score"), `decision_threshold`, `feature_stats`, `models_comparison`, and `plot_data`.

## Local Setup & Running Tests

```bash
cp .env.example .env
pip install -r requirements-train.txt -r requirements-dev.txt
python -m pytest -v
```

*(Never commit `.env`, `*.db`, `.cache/`, `mlruns/`, or raw database exports.)*

## Gate 1 Verification Summary (M1 Snapshot Check)

Verified against Project 1's local 30-day `earthquakes.db` snapshot (re-verify against live Neon Cloud SQL during Stage 3 production training):

- **Rows:** `10,025` valid / `10,025` loaded (`0` dropped, `0` target mismatches)
- **Split (80/20 chronological):**
  - Train: `8,020` rows (`163` positive, **`2.03%`** base rate), `2026-10-05T08:25:01Z` -> `2026-10-28T03:34:04Z`
  - Test: `2,005` rows (`43` positive, **`2.14%`** base rate), `2026-10-28T03:39:19Z` -> `2026-11-04T07:53:23Z`
  - Zero boundary timestamp overlap and zero ID overlap
- **4-fold `TimeSeriesSplit` validation positives:** `41`, `12`, `35`, `59` (all folds >= `5` minimum)
- **Audited data findings:** `2` duplicate timestamps (broken deterministically by `id`), `285` valid negative depths retained, `9` events with `nst == 0`, `0` Null-Island coordinates, sparse train missingness (`gap: 1`, `dmin: 2`)
- **Automated tests:** `38 passed` offline (`python -m pytest -v`)
