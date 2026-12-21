"""SQLite connection and schema management for the fingerprint registry."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from content_id.constants.media import FINGERPRINT_FORMAT_VERSION
from content_id.exceptions.registry import RegistryError

_CONNECT_TIMEOUT_SECONDS = 1.0

_SCHEMA_STATEMENTS = (
    (
        "CREATE TABLE IF NOT EXISTS fingerprints ("
        "id TEXT PRIMARY KEY, "
        "format_version INTEGER NOT NULL, "
        "sha256 TEXT NOT NULL, "
        "signature BLOB NOT NULL, "
        "fingerprint BLOB NOT NULL)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_fingerprints_sha256 ON fingerprints(sha256)",
    (
        "CREATE TABLE IF NOT EXISTS fingerprint_buckets ("
        "fingerprint_id TEXT NOT NULL, "
        "bucket INTEGER NOT NULL, "
        "PRIMARY KEY (fingerprint_id, bucket), "
        "FOREIGN KEY (fingerprint_id) REFERENCES fingerprints(id) ON DELETE CASCADE)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_fingerprint_buckets_bucket ON fingerprint_buckets(bucket)",
)


def _connect(path: Path, mode: str) -> sqlite3.Connection:
    """Open a SQLite connection with explicit isolation and busy timeout."""
    uri = f"{path.resolve().as_uri()}?mode={mode}"
    try:
        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=_CONNECT_TIMEOUT_SECONDS,
            isolation_level=None,
        )
        connection.execute("PRAGMA foreign_keys = ON")
    except sqlite3.Error as error:
        raise RegistryError(f"cannot open registry database: {error}") from error
    return connection


def connect_readonly(path: Path) -> sqlite3.Connection:
    """Open an existing registry database in read-only mode.

    Raises:
        RegistryError: The database cannot be opened.
    """
    return _connect(path, "ro")


def connect_writable(path: Path, *, create: bool) -> sqlite3.Connection:
    """Open an existing registry database for writing or create a new one.

    Raises:
        RegistryError: The database cannot be opened.
    """
    return _connect(path, "rwc" if create and not path.exists() else "rw")


def create_schema(connection: sqlite3.Connection) -> None:
    """Create idempotent registry tables and indexes."""
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)


def ensure_initialized(connection: sqlite3.Connection) -> None:
    """Verify the registry schema exists and all record versions are supported.

    Raises:
        RegistryError: The schema is missing or a record version is unsupported.
    """
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
        ("fingerprints", "fingerprint_buckets"),
    ).fetchall()
    if {str(row[0]) for row in rows} != {"fingerprints", "fingerprint_buckets"}:
        raise RegistryError("database is not a content-id registry")
    version_row = connection.execute(
        "SELECT format_version FROM fingerprints WHERE format_version != ? LIMIT ?",
        (FINGERPRINT_FORMAT_VERSION, 1),
    ).fetchone()
    if version_row is not None:
        raise RegistryError(f"unsupported fingerprint format version: {version_row[0]}")
