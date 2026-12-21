"""Unit tests for registry CRUD, matching, prefiltering and error handling."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from content_id.exceptions.cli import MediaAnalysisError
from content_id.exceptions.registry import RegistryError
from content_id.registry import service
from content_id.registry.signature import build_signature
from content_id.schemas.content_id.fingerprint import MediaFingerprint
from content_id.similarity import encode_fingerprint


def _fingerprint(
    *,
    sha256: str | None = None,
    offset: float = 0.0,
    audio: bool = False,
) -> MediaFingerprint:
    patterns = np.zeros((4, 16), dtype=np.float64)
    for index in range(4):
        patterns[index, index] = 1.0
    colors = (
        np.array(
            [
                [20.0 + offset, 40.0 + offset, 60.0 + offset],
                [50.0 + offset, 70.0 + offset, 90.0 + offset],
                [80.0 + offset, 100.0 + offset, 120.0 + offset],
                [110.0 + offset, 130.0 + offset, 150.0 + offset],
            ]
        )
        % 256.0
    )
    contrast = np.array([10.0, 30.0, 50.0, 70.0], dtype=np.float64)
    audio_features = (
        np.array(
            [[0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 2,
            dtype=np.float64,
        )
        if audio
        else None
    )
    digest = sha256 or f"{int(offset) % 256:064x}"
    return MediaFingerprint(
        format_version=1,
        sha256=digest,
        patterns=patterns,
        colors=colors,
        contrast=contrast,
        audio=audio_features,
    )


def _patch_extract(monkeypatch: pytest.MonkeyPatch, mapping: dict[Path, MediaFingerprint]) -> None:
    def fake_extract(
        path: Path, *, ffmpeg_executable: str, deadline: float | None = None
    ) -> MediaFingerprint:
        assert ffmpeg_executable == "/opt/ffmpeg"
        assert deadline is None or deadline > 0.0
        return mapping[path]

    monkeypatch.setattr(service, "extract_fingerprint", fake_extract)


def _make_file(path: Path) -> Path:
    path.write_bytes(b"media-bytes")
    return path


def _row_count(db_path: Path) -> int:
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute("SELECT COUNT(*) FROM fingerprints").fetchone()
    finally:
        connection.close()
    assert row is not None
    return int(row[0])


def test_add_creates_schema_and_upserts_without_growing_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    first = _fingerprint(sha256="1" * 64, offset=1.0)
    second = _fingerprint(sha256="2" * 64, offset=2.0, audio=True)
    _patch_extract(monkeypatch, {media: first})

    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    assert db_path.exists()
    assert _row_count(db_path) == 1
    first_buckets = _bucket_count(db_path, "clip")

    _patch_extract(monkeypatch, {media: second})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")

    assert _row_count(db_path) == 1
    assert _bucket_count(db_path, "clip") > 0
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT sha256, format_version, fingerprint FROM fingerprints WHERE id = ?",
            ("clip",),
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    assert row[0] == "2" * 64
    assert row[1] == 1
    assert first_buckets >= 0


def _bucket_count(db_path: Path, record_id: str) -> int:
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT COUNT(*) FROM fingerprint_buckets WHERE fingerprint_id = ?",
            (record_id,),
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    return int(row[0])


def test_add_converts_oversized_fingerprint_to_media_analysis_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "long.mp4")
    db_path = tmp_path / "registry.db"
    oversized = MediaFingerprint(
        format_version=1,
        sha256="a" * 64,
        patterns=np.zeros((4096, 1024), dtype=np.float64),
        colors=np.zeros((4096, 3), dtype=np.float64),
        contrast=np.zeros((4096,), dtype=np.float64),
        audio=None,
    )
    _patch_extract(monkeypatch, {media: oversized})

    with pytest.raises(MediaAnalysisError, match="cannot encode fingerprint"):
        service.add_fingerprint(db_path, "long", media, ffmpeg_executable="/opt/ffmpeg")
    assert not db_path.exists()


def test_add_rejects_foreign_and_unsupported_databases_without_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="a" * 64)})
    foreign = tmp_path / "foreign.db"
    connection = sqlite3.connect(foreign)
    try:
        connection.execute("CREATE TABLE other (value TEXT)")
        connection.execute("INSERT INTO other VALUES ('keep')")
        connection.commit()
    finally:
        connection.close()
    foreign_before = foreign.read_bytes()

    with pytest.raises(RegistryError, match="not a content-id registry"):
        service.add_fingerprint(foreign, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    assert foreign.read_bytes() == foreign_before

    registry = tmp_path / "registry.db"
    service.add_fingerprint(registry, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    connection = sqlite3.connect(registry)
    try:
        connection.execute("UPDATE fingerprints SET format_version = 99 WHERE id = 'clip'")
        connection.commit()
    finally:
        connection.close()
    registry_before = registry.read_bytes()

    with pytest.raises(RegistryError, match="unsupported fingerprint format version: 99"):
        service.add_fingerprint(registry, "second", media, ffmpeg_executable="/opt/ffmpeg")
    assert registry.read_bytes() == registry_before


def test_match_accepts_top_larger_than_sqlite_integer_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    candidate = _make_file(tmp_path / "candidate.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="a" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    _patch_extract(monkeypatch, {candidate: _fingerprint(sha256="b" * 64)})

    matches = service.match_fingerprint(
        db_path, candidate, ffmpeg_executable="/opt/ffmpeg", top=10**20
    )

    assert [item["id"] for item in matches] == ["clip"]


def test_remove_is_idempotent_and_cleans_buckets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="a" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")

    service.remove_fingerprint(db_path, "clip")
    service.remove_fingerprint(db_path, "missing")

    assert _row_count(db_path) == 0
    assert _bucket_count(db_path, "clip") == 0


def test_add_failure_does_not_create_new_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "broken.mp4")
    db_path = tmp_path / "missing" / "registry.db"

    def fail(*_args: object, **_kwargs: object) -> MediaFingerprint:
        raise RegistryError("decode failed before database")

    monkeypatch.setattr(service, "extract_fingerprint", fail)

    with pytest.raises(RegistryError, match="decode failed"):
        service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    assert not db_path.exists()


def test_sql_injection_identifier_is_stored_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    injected = "x'; DROP TABLE fingerprints; --"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="b" * 64)})

    service.add_fingerprint(db_path, injected, media, ffmpeg_executable="/opt/ffmpeg")

    assert _row_count(db_path) == 1
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute("SELECT id FROM fingerprints WHERE id = ?", (injected,)).fetchone()
    finally:
        connection.close()
    assert row == (injected,)
    service.remove_fingerprint(db_path, injected)
    assert _row_count(db_path) == 0


def test_match_returns_deterministic_sorted_ties_and_duplicate_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "registry.db"
    duplicate_sha = "c" * 64
    files = {
        "z": tmp_path / "z.mp4",
        "a": tmp_path / "a.mp4",
        "other": tmp_path / "other.mp4",
        "candidate": tmp_path / "candidate.mp4",
    }
    for path in files.values():
        _make_file(path)
    mapping = {
        files["z"]: _fingerprint(sha256=duplicate_sha, offset=10.0),
        files["a"]: _fingerprint(sha256=duplicate_sha, offset=20.0),
        files["other"]: _fingerprint(sha256="d" * 64, offset=90.0),
        files["candidate"]: _fingerprint(sha256=duplicate_sha, offset=30.0),
    }
    _patch_extract(monkeypatch, mapping)
    for record_id in ("z", "a", "other"):
        service.add_fingerprint(
            db_path, record_id, files[record_id], ffmpeg_executable="/opt/ffmpeg"
        )

    matches = service.match_fingerprint(
        db_path,
        files["candidate"],
        ffmpeg_executable="/opt/ffmpeg",
        top=2,
    )

    assert [item["id"] for item in matches] == ["a", "z"]
    assert all(item["similarity"] == 1.0 for item in matches)


def test_match_on_empty_registry_returns_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    candidate = _make_file(tmp_path / "candidate.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="e" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    service.remove_fingerprint(db_path, "clip")
    _patch_extract(monkeypatch, {candidate: _fingerprint(sha256="f" * 64)})

    assert (
        service.match_fingerprint(db_path, candidate, ffmpeg_executable="/opt/ffmpeg", top=5) == []
    )


def test_match_top_larger_than_record_count_returns_all_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "registry.db"
    mapping: dict[Path, MediaFingerprint] = {}
    for index in range(15):
        path = _make_file(tmp_path / f"clip-{index}.mp4")
        mapping[path] = _fingerprint(sha256=f"{index + 1:064x}", offset=float(index * 10))
        _patch_extract(monkeypatch, mapping)
        service.add_fingerprint(db_path, f"clip-{index:02d}", path, ffmpeg_executable="/opt/ffmpeg")
    candidate_path = _make_file(tmp_path / "candidate.mp4")
    mapping[candidate_path] = _fingerprint(sha256="f" * 64, offset=25.0)
    _patch_extract(monkeypatch, mapping)

    matches = service.match_fingerprint(
        db_path, candidate_path, ffmpeg_executable="/opt/ffmpeg", top=50
    )

    assert len(matches) == 15
    assert {item["id"] for item in matches} == {f"clip-{index:02d}" for index in range(15)}
    assert matches == sorted(matches, key=lambda item: (-item["similarity"], item["id"]))


def test_match_uses_indexed_sha_and_bucket_prefilter_with_short_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "registry.db"
    mapping: dict[Path, MediaFingerprint] = {}
    target_path = _make_file(tmp_path / "target.mp4")
    target = _fingerprint(sha256="9" * 64, offset=40.0)
    mapping[target_path] = target
    _patch_extract(monkeypatch, mapping)
    service.add_fingerprint(db_path, "target", target_path, ffmpeg_executable="/opt/ffmpeg")
    for index in range(30):
        path = _make_file(tmp_path / f"clip-{index}.mp4")
        mapping[path] = _fingerprint(sha256=f"{index + 1:064x}", offset=float((index * 17) % 200))
        service.add_fingerprint(db_path, f"clip-{index}", path, ffmpeg_executable="/opt/ffmpeg")
    candidate_path = _make_file(tmp_path / "candidate.mp4")
    candidate = _fingerprint(sha256="8" * 64, offset=40.0)
    mapping[candidate_path] = candidate
    _patch_extract(monkeypatch, mapping)
    calls = 0
    original_compare = service.compare_fingerprints

    def counting_compare(*args: object, **kwargs: object) -> float:
        nonlocal calls
        calls += 1
        return original_compare(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(service, "compare_fingerprints", counting_compare)

    matches = service.match_fingerprint(
        db_path, candidate_path, ffmpeg_executable="/opt/ffmpeg", top=5
    )

    assert matches[0]["id"] == "target"
    assert matches[0]["similarity"] == pytest.approx(1.0)
    assert 1 <= calls <= service._SHORTLIST_LIMIT
    assert len(matches) <= 5


def test_indexes_are_available_for_sha_and_bucket_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="7" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    connection = sqlite3.connect(db_path)
    try:
        sha_plan = " ".join(
            str(row[-1])
            for row in connection.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM fingerprints WHERE sha256 = ?", ("7" * 64,)
            ).fetchall()
        )
        bucket_plan = " ".join(
            str(row[-1])
            for row in connection.execute(
                "EXPLAIN QUERY PLAN SELECT fingerprint_id FROM fingerprint_buckets "
                "WHERE bucket = ?",
                (0,),
            ).fetchall()
        )
    finally:
        connection.close()
    assert "idx_fingerprints_sha256" in sha_plan
    assert "idx_fingerprint_buckets_bucket" in bucket_plan


def test_unsupported_record_version_is_explicit_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    candidate = _make_file(tmp_path / "candidate.mp4")
    db_path = tmp_path / "registry.db"
    fp = _fingerprint(sha256="5" * 64)
    _patch_extract(monkeypatch, {media: fp})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("UPDATE fingerprints SET format_version = ? WHERE id = ?", (99, "clip"))
        connection.commit()
    finally:
        connection.close()
    _patch_extract(monkeypatch, {candidate: _fingerprint(sha256="6" * 64)})

    with pytest.raises(RegistryError, match="unsupported fingerprint format version: 99"):
        service.match_fingerprint(db_path, candidate, ffmpeg_executable="/opt/ffmpeg", top=5)


def test_unsupported_blob_version_is_explicit_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    candidate = _make_file(tmp_path / "candidate.mp4")
    db_path = tmp_path / "registry.db"
    candidate_fp = _fingerprint(sha256="4" * 64)
    bad_fp = _fingerprint(sha256="4" * 64, offset=30.0)
    bad_v2 = MediaFingerprint(
        format_version=2,
        sha256=bad_fp.sha256,
        patterns=bad_fp.patterns,
        colors=bad_fp.colors,
        contrast=bad_fp.contrast,
        audio=None,
    )
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="3" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    signature, _ = build_signature(bad_v2)
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            "UPDATE fingerprints SET sha256 = ?, signature = ?, fingerprint = ? WHERE id = ?",
            (candidate_fp.sha256, signature, encode_fingerprint(bad_v2), "clip"),
        )
        connection.commit()
    finally:
        connection.close()
    _patch_extract(monkeypatch, {candidate: candidate_fp})

    with pytest.raises(RegistryError, match="unsupported fingerprint format version: 2"):
        service.match_fingerprint(db_path, candidate, ffmpeg_executable="/opt/ffmpeg", top=5)


def test_missing_broken_and_uninitialized_databases_raise_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    missing = tmp_path / "missing.db"
    broken = tmp_path / "broken.db"
    broken.write_text("this is not sqlite")
    empty_sqlite = tmp_path / "empty.db"
    sqlite3.connect(empty_sqlite).close()
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="2" * 64)})

    for db_path in (missing, broken, empty_sqlite):
        with pytest.raises(RegistryError):
            service.match_fingerprint(db_path, media, ffmpeg_executable="/opt/ffmpeg", top=5)
    with pytest.raises(RegistryError):
        service.remove_fingerprint(missing, "clip")
    with pytest.raises(RegistryError):
        service.remove_fingerprint(empty_sqlite, "clip")
    with pytest.raises(RegistryError):
        service.match_fingerprint(broken, media, ffmpeg_executable="/opt/ffmpeg", top=0)


def test_locked_database_reports_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="1" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    locker = sqlite3.connect(db_path, isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RegistryError, match="locked|cannot|write"):
            service.remove_fingerprint(db_path, "clip")
    finally:
        locker.execute("ROLLBACK")
        locker.close()


def test_remove_on_readonly_database_reports_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _make_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    _patch_extract(monkeypatch, {media: _fingerprint(sha256="0" * 64)})
    service.add_fingerprint(db_path, "clip", media, ffmpeg_executable="/opt/ffmpeg")
    db_path.chmod(0o444)
    try:
        with pytest.raises(RegistryError):
            service.remove_fingerprint(db_path, "clip")
    finally:
        db_path.chmod(0o644)
    assert _row_count(db_path) == 1


def test_parse_top_unit_errors_and_valid(tmp_path: Path) -> None:
    from content_id.cli.validation import parse_top

    assert parse_top("7") == (7, None)
    assert parse_top("0") == (None, "--top must be a positive integer: 0")
    assert parse_top("-3") == (None, "--top must be a positive integer: -3")
    assert parse_top("abc") == (None, "--top must be a positive integer: abc")
