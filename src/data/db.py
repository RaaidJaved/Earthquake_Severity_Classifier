"""Read-only database loader for Project 1 (Neon PostgreSQL / SQLite fallback).

Enforces:
- Strict explicit column SELECT allowlist (never `SELECT *`)
- Deterministic chronological ORDER BY `time_epoch ASC, id ASC`
- `sslmode=require` on remote PostgreSQL (Neon Cloud SQL)
- Read-only transactions at the SQL session level
- Credential-safe URL redaction in logs and cache sidecar metadata
- Optional atomic local CSV cache for fast, reproducible training runs
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import OperationalError

from src.config import (
    DEFAULT_DB_TABLE,
    DEFAULT_DB_URL,
    EVENT_ID_COLUMN,
    ORDER_TIME_COLUMN,
    SQL_ALLOWED_COLUMNS,
    validate_table_name,
)

logger = logging.getLogger(__name__)

_LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def path_to_sqlite_url(path: Path | str) -> str:
    """Convert a filesystem path (including Windows spaces) to a SQLAlchemy SQLite URL."""
    resolved = Path(path).expanduser().resolve()
    return URL.create(drivername="sqlite", database=str(resolved)).render_as_string(
        hide_password=False
    )


def normalize_database_url(raw_url: str | None) -> str:
    """Normalize PostgreSQL URLs to SQLAlchemy psycopg2 format and enforce SSL remotely."""
    if raw_url is None or not raw_url.strip():
        return DEFAULT_DB_URL

    url_str = raw_url.strip()
    if url_str.startswith("postgres://"):
        url_str = url_str.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url_str.startswith("postgresql://") and not url_str.startswith("postgresql+"):
        url_str = url_str.replace("postgresql://", "postgresql+psycopg2://", 1)

    parsed = make_url(url_str)
    if parsed.get_backend_name() == "postgresql":
        host = (parsed.host or "").lower()
        query = dict(parsed.query)
        if "sslmode" not in query and host not in _LOCAL_HOSTS:
            query["sslmode"] = "require"
            parsed = parsed.set(query=query)
        return parsed.render_as_string(hide_password=False)

    return url_str


def redact_database_url(raw_url: str) -> str:
    """Return a log-safe URL string with password stripped."""
    try:
        return make_url(raw_url).render_as_string(hide_password=True)
    except Exception:
        scheme = raw_url.split(":", 1)[0] if ":" in raw_url else "unknown"
        return f"{scheme}://<redacted>"


def build_explicit_select_sql(table_name: str = DEFAULT_DB_TABLE) -> str:
    """Build a read-only SELECT statement projecting only allowlisted columns."""
    safe_table = validate_table_name(table_name)
    cols = ", ".join(SQL_ALLOWED_COLUMNS)
    return (
        f"SELECT {cols} "
        f"FROM {safe_table} "
        f"ORDER BY {ORDER_TIME_COLUMN} ASC, {EVENT_ID_COLUMN} ASC"
    )


def create_readonly_engine(
    database_url: str | None = None,
    timeout_seconds: int = 30,
) -> Engine:
    """Create a SQLAlchemy engine tuned for read-only Neon PostgreSQL or SQLite access."""
    normalized = normalize_database_url(database_url)
    parsed = make_url(normalized)
    backend = parsed.get_backend_name()

    if backend == "sqlite":
        return create_engine(
            normalized,
            echo=False,
            connect_args={"check_same_thread": False},
        )

    return create_engine(
        normalized,
        echo=False,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={"connect_timeout": timeout_seconds},
    )


def _cache_meta_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def _write_cache_atomic(
    df: pd.DataFrame,
    cache_path: Path,
    *,
    source_url_redacted: str,
    table_name: str,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{cache_path.name}.",
        suffix=".tmp",
        dir=cache_path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, cache_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    meta = {
        "source_url_redacted": source_url_redacted,
        "table_name": table_name,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = _cache_meta_path(cache_path)
    fd_m, tmp_meta_name = tempfile.mkstemp(
        prefix=f".{meta_path.name}.",
        suffix=".tmp",
        dir=meta_path.parent,
    )
    tmp_meta_path = Path(tmp_meta_name)
    try:
        os.close(fd_m)
        tmp_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta_path, meta_path)
    except Exception:
        if tmp_meta_path.exists():
            tmp_meta_path.unlink()
        raise


def _read_cache(cache_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        cache_path,
        dtype={EVENT_ID_COLUMN: str},
    )
    missing = [col for col in SQL_ALLOWED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Cache file {cache_path} is missing required columns: {missing}")
    extra = [col for col in df.columns if col not in SQL_ALLOWED_COLUMNS]
    if extra:
        raise ValueError(f"Cache file {cache_path} contains non-allowlisted columns: {extra}")
    return df.loc[:, list(SQL_ALLOWED_COLUMNS)].copy()


def _query_once(engine: Engine, sql: str) -> pd.DataFrame:
    backend = engine.dialect.name
    with engine.connect() as conn:
        if backend == "postgresql":
            conn.execute(text("SET TRANSACTION READ ONLY"))
        elif backend == "sqlite":
            conn.execute(text("PRAGMA query_only = ON"))
        df = pd.read_sql_query(text(sql), conn)
        conn.rollback()
    return df


def load_earthquakes_from_db(
    database_url: str | None = None,
    *,
    table_name: str = DEFAULT_DB_TABLE,
    cache_path: Path | str | None = None,
    refresh_cache: bool = False,
    timeout_seconds: int = 30,
    max_retries: int = 3,
    retry_backoff_seconds: float = 1.0,
) -> pd.DataFrame:
    """Load allowlisted earthquake columns from Neon PostgreSQL, SQLite, or local cache."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}.")

    resolved_cache = Path(cache_path) if cache_path is not None else None
    if resolved_cache is not None and resolved_cache.exists() and not refresh_cache:
        logger.info("Loading earthquake snapshot from local cache: %s", resolved_cache)
        return _read_cache(resolved_cache)

    sql = build_explicit_select_sql(table_name)
    normalized_url = normalize_database_url(database_url)
    redacted_url = redact_database_url(normalized_url)
    engine = create_readonly_engine(normalized_url, timeout_seconds=timeout_seconds)

    last_error: Exception | None = None
    try:
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Querying table '%s' from %s (attempt %d/%d)",
                    table_name,
                    redacted_url,
                    attempt,
                    max_retries,
                )
                df = _query_once(engine, sql)
                break
            except OperationalError as exc:
                last_error = exc
                if attempt == max_retries:
                    logger.error(
                        "Database query failed after %d attempts against %s",
                        max_retries,
                        redacted_url,
                    )
                    raise
                sleep_s = retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient database error (attempt %d/%d); retrying in %.1fs",
                    attempt,
                    max_retries,
                    sleep_s,
                )
                time.sleep(sleep_s)
        else:  # pragma: no cover - defensive guard
            if last_error is not None:
                raise last_error
            raise RuntimeError("Unexpected retry termination while querying database.")
    finally:
        engine.dispose()

    missing = [col for col in SQL_ALLOWED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Database result is missing required columns: {missing}")

    df = df.loc[:, list(SQL_ALLOWED_COLUMNS)].copy()
    if resolved_cache is not None:
        _write_cache_atomic(
            df,
            resolved_cache,
            source_url_redacted=redacted_url,
            table_name=table_name,
        )
        logger.info("Saved %d rows to local cache: %s", len(df), resolved_cache)

    logger.info("Loaded %d earthquake rows (read-only allowlist projection).", len(df))
    return df
