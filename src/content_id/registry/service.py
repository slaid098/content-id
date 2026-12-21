"""Fingerprint registry operations: add, remove, validate and match."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

from content_id.constants.media import FINGERPRINT_FORMAT_VERSION
from content_id.exceptions.cli import MediaAnalysisError
from content_id.exceptions.registry import RegistryError
from content_id.exceptions.similarity import FingerprintFormatError
from content_id.registry.db import (
    connect_readonly,
    connect_writable,
    create_schema,
    ensure_initialized,
)
from content_id.registry.signature import build_signature
from content_id.schemas.content_id.fingerprint import MediaFingerprint
from content_id.schemas.content_id.match import MatchItem
from content_id.similarity import (
    compare_fingerprints,
    decode_fingerprint,
    encode_fingerprint,
    extract_fingerprint,
)

_PROBE_LIMIT = 64
_SHORTLIST_LIMIT = 12
_MAX_SQL_LIMIT = 2**63 - 1
_UPSERT_SQL = (
    "INSERT INTO fingerprints (id, format_version, sha256, signature, fingerprint) "
    "VALUES (?, ?, ?, ?, ?) "
    "ON CONFLICT(id) DO UPDATE SET "
    "format_version = excluded.format_version, "
    "sha256 = excluded.sha256, "
    "signature = excluded.signature, "
    "fingerprint = excluded.fingerprint"
)
_DELETE_BUCKETS_SQL = "DELETE FROM fingerprint_buckets WHERE fingerprint_id = ?"
_DELETE_FINGERPRINT_SQL = "DELETE FROM fingerprints WHERE id = ?"
_INSERT_BUCKET_SQL = "INSERT INTO fingerprint_buckets (fingerprint_id, bucket) VALUES (?, ?)"
_SELECT_ID_BY_SHA_SQL = "SELECT id FROM fingerprints WHERE sha256 = ?"
_SELECT_IDS_BY_BUCKET_SQL = "SELECT fingerprint_id FROM fingerprint_buckets WHERE bucket = ?"
_SELECT_SIGNATURE_SQL = "SELECT signature FROM fingerprints WHERE id = ?"
_SELECT_IDS_ORDERED_SQL = "SELECT id FROM fingerprints ORDER BY id LIMIT ?"
_SELECT_RECORD_SQL = "SELECT format_version, fingerprint FROM fingerprints WHERE id = ?"


def validate_database(db_path: Path) -> None:
    """Verify that an existing database is an initialized registry.

    Raises:
        RegistryError: The database is missing, unreadable, corrupt or has an
            unsupported fingerprint format version.
    """
    try:
        connection = connect_readonly(db_path)
        try:
            ensure_initialized(connection)
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise RegistryError(f"cannot read registry database: {error}") from error


def add_fingerprint(
    db_path: Path,
    record_id: str,
    file_path: Path,
    *,
    ffmpeg_executable: str,
) -> None:
    """Extract a file fingerprint and atomically upsert it under an identifier.

    Args:
        db_path: SQLite database path; created with its schema when absent.
        record_id: Non-empty identifier of the stored fingerprint.
        file_path: Media file to decode and fingerprint.
        ffmpeg_executable: Path to an executable FFmpeg binary.

    Raises:
        MediaAnalysisError: The media file cannot be decoded.
        RegistryError: The identifier is empty or the database write failed.
    """
    if not record_id.strip():
        raise RegistryError("id must not be empty")
    fingerprint = extract_fingerprint(file_path, ffmpeg_executable=ffmpeg_executable)
    try:
        blob = encode_fingerprint(fingerprint)
    except FingerprintFormatError as error:
        raise MediaAnalysisError(f"cannot encode fingerprint: {error}") from error
    signature, buckets = build_signature(fingerprint)
    existed = db_path.exists()
    try:
        connection = connect_writable(db_path, create=not existed)
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if existed:
                    ensure_initialized(connection)
                else:
                    create_schema(connection)
                connection.execute(
                    _UPSERT_SQL,
                    (
                        record_id,
                        fingerprint.format_version,
                        fingerprint.sha256,
                        signature,
                        blob,
                    ),
                )
                connection.execute(_DELETE_BUCKETS_SQL, (record_id,))
                connection.executemany(
                    _INSERT_BUCKET_SQL,
                    [(record_id, bucket) for bucket in buckets],
                )
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise RegistryError(f"cannot write registry database: {error}") from error


def remove_fingerprint(db_path: Path, record_id: str) -> None:
    """Atomically delete a stored fingerprint; missing identifiers are ignored.

    Args:
        db_path: Existing SQLite registry database path.
        record_id: Non-empty identifier to remove.

    Raises:
        RegistryError: The identifier is empty or the database is invalid.
    """
    if not record_id.strip():
        raise RegistryError("id must not be empty")
    try:
        connection = connect_writable(db_path, create=False)
        try:
            ensure_initialized(connection)
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(_DELETE_BUCKETS_SQL, (record_id,))
                connection.execute(_DELETE_FINGERPRINT_SQL, (record_id,))
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise RegistryError(f"cannot write registry database: {error}") from error


def _signature_distance(first: bytes, second: bytes) -> int:
    """Return a coarse L1 distance between two fixed-size signatures."""
    if len(first) != len(second):
        return 1_000_000
    return sum(abs(left - right) for left, right in zip(first, second, strict=True))


def _probe_ranked(
    connection: sqlite3.Connection,
    signature: bytes,
    buckets: tuple[int, ...],
    exact_ids: set[str],
) -> list[tuple[str, int, int]]:
    """Return bucket-hit candidates ordered by hits, coarse distance and id."""
    hits: dict[str, int] = {}
    for bucket in buckets:
        rows = connection.execute(_SELECT_IDS_BY_BUCKET_SQL, (bucket,)).fetchall()
        for (record_id,) in rows:
            text_id = str(record_id)
            hits[text_id] = hits.get(text_id, 0) + 1
    ranked = sorted(hits.items(), key=lambda item: (-item[1], item[0]))[:_PROBE_LIMIT]
    probes: list[tuple[str, int, int]] = []
    for record_id, hit_count in ranked:
        if record_id in exact_ids:
            continue
        row = connection.execute(_SELECT_SIGNATURE_SQL, (record_id,)).fetchone()
        distance = _signature_distance(signature, bytes(row[0])) if row is not None else 1_000_000
        probes.append((record_id, hit_count, distance))
    probes.sort(key=lambda item: (-item[1], item[2], item[0]))
    return probes


def _select_shortlist(
    connection: sqlite3.Connection,
    sha256: str,
    signature: bytes,
    buckets: tuple[int, ...],
    limit: int,
) -> list[str]:
    """Select exact digest matches plus a short coarse-prefiltered shortlist."""
    exact_ids = [
        str(row[0]) for row in connection.execute(_SELECT_ID_BY_SHA_SQL, (sha256,)).fetchall()
    ]
    selected = list(dict.fromkeys(exact_ids))
    for record_id, _, _ in _probe_ranked(connection, signature, buckets, set(selected)):
        if len(selected) >= limit:
            break
        if record_id not in selected:
            selected.append(record_id)
    if len(selected) < limit:
        sql_limit = min(limit, _MAX_SQL_LIMIT)
        rows = connection.execute(_SELECT_IDS_ORDERED_SQL, (sql_limit,)).fetchall()
        for (record_id,) in rows:
            if len(selected) >= limit:
                break
            text_id = str(record_id)
            if text_id not in selected:
                selected.append(text_id)
    return selected


def _load_stored_fingerprint(connection: sqlite3.Connection, record_id: str) -> MediaFingerprint:
    """Load and decode one stored fingerprint with explicit version checks."""
    row = connection.execute(_SELECT_RECORD_SQL, (record_id,)).fetchone()
    if row is None:
        raise RegistryError(f"fingerprint record not found: {record_id}")
    version, blob = row
    if int(version) != FINGERPRINT_FORMAT_VERSION:
        raise RegistryError(f"unsupported fingerprint format version: {version}")
    try:
        fingerprint = decode_fingerprint(bytes(blob))
    except FingerprintFormatError as error:
        raise RegistryError(f"invalid fingerprint for id={record_id}: {error}") from error
    if fingerprint.format_version != FINGERPRINT_FORMAT_VERSION:
        raise RegistryError(f"unsupported fingerprint format version: {fingerprint.format_version}")
    return fingerprint


def _score_shortlist(
    connection: sqlite3.Connection,
    candidate: MediaFingerprint,
    shortlist: list[str],
    top: int,
) -> list[MatchItem]:
    """Fully score the shortlisted stored fingerprints and return sorted matches."""
    matches: list[MatchItem] = []
    for record_id in shortlist:
        stored = _load_stored_fingerprint(connection, record_id)
        score = float(compare_fingerprints(stored, candidate))
        matches.append({"id": record_id, "similarity": score if math.isfinite(score) else 0.0})
    matches.sort(key=lambda item: (-item["similarity"], item["id"]))
    return matches[:top]


def match_fingerprint(
    db_path: Path,
    candidate_path: Path,
    *,
    ffmpeg_executable: str,
    top: int,
) -> list[MatchItem]:
    """Match a decoded candidate file against the stored registry fingerprints.

    Args:
        db_path: Existing SQLite registry database path.
        candidate_path: Candidate media file decoded exactly once.
        ffmpeg_executable: Path to an executable FFmpeg binary.
        top: Positive maximum number of returned matches.

    Returns:
        Matches sorted by similarity descending, then identifier ascending.

    Raises:
        MediaAnalysisError: The candidate media file cannot be decoded.
        RegistryError: The database is invalid or the top limit is not positive.
    """
    if top <= 0:
        raise RegistryError("top must be a positive integer")
    validate_database(db_path)
    candidate = extract_fingerprint(candidate_path, ffmpeg_executable=ffmpeg_executable)
    signature, buckets = build_signature(candidate)
    shortlist_limit = max(top, _SHORTLIST_LIMIT)
    try:
        connection = connect_readonly(db_path)
        try:
            shortlist = _select_shortlist(
                connection,
                candidate.sha256,
                signature,
                buckets,
                shortlist_limit,
            )
            return _score_shortlist(connection, candidate, shortlist, top)
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise RegistryError(f"cannot read registry database: {error}") from error
