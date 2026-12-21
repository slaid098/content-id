"""Integration tests for the SQLite fingerprint registry on synthetic media."""

from __future__ import annotations

import sqlite3
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from content_id.exceptions.cli import MediaAnalysisError
from content_id.exceptions.registry import RegistryError
from content_id.registry import add_fingerprint, match_fingerprint, remove_fingerprint
from content_id.registry.signature import build_signature
from content_id.schemas.content_id.fingerprint import MediaFingerprint
from content_id.similarity import encode_fingerprint, extract_fingerprint

pytestmark = pytest.mark.integration


def _ffmpeg() -> str:
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def _generate(output: Path, arguments: list[str]) -> Path:
    subprocess.run(
        [_ffmpeg(), "-y", "-v", "error", *arguments, str(output)],
        check=True,
        capture_output=True,
    )
    return output


def _encode(output: Path, arguments: list[str], *, audio: bool = True) -> Path:
    tail = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    if audio:
        tail += ["-c:a", "aac"]
    return _generate(output, [*arguments, *tail])


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("registry-media")
    original = _encode(
        root / "original.mp4",
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-shortest",
        ],
    )
    identical = root / "identical.mp4"
    identical.write_bytes(original.read_bytes())
    reencoded = _encode(
        root / "reencoded.mp4",
        [
            "-i",
            str(original),
            "-vf",
            "scale=128:96,noise=alls=8:allf=t",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
        ],
    )
    hflip = _encode(root / "hflip.mp4", ["-i", str(original), "-vf", "hflip"])
    different = _encode(
        root / "different.mp4",
        [
            "-f",
            "lavfi",
            "-i",
            "smptebars=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=2",
            "-shortest",
        ],
    )
    different2 = _encode(
        root / "different2.mp4",
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:duration=2",
            "-shortest",
        ],
    )
    silent = _encode(
        root / "silent.mp4",
        ["-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10"],
        audio=False,
    )
    silent_transformed = _encode(
        root / "silent_transformed.mp4",
        ["-i", str(silent), "-vf", "hflip,scale=128:96"],
        audio=False,
    )
    text = root / "broken.mp4"
    text.write_text("not a video")
    return {
        "original": original,
        "identical": identical,
        "reencoded": reencoded,
        "hflip": hflip,
        "different": different,
        "different2": different2,
        "silent": silent,
        "silent_transformed": silent_transformed,
        "broken": text,
    }


def test_fingerprint_for_twenty_second_media_is_compact(tmp_path: Path) -> None:
    clip = _encode(
        tmp_path / "long.mp4",
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=20:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=20",
            "-shortest",
        ],
    )

    fingerprint = extract_fingerprint(clip, ffmpeg_executable=_ffmpeg())
    encoded = encode_fingerprint(fingerprint)

    assert fingerprint.format_version == 1
    assert len(fingerprint.sha256) == 64
    assert len(encoded) <= 64 * 1024


def test_exact_transformed_and_independent_matches(media: dict[str, Path], tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    add_fingerprint(db_path, "original", media["original"], ffmpeg_executable=_ffmpeg())

    exact = match_fingerprint(db_path, media["identical"], ffmpeg_executable=_ffmpeg(), top=5)
    reencoded = match_fingerprint(db_path, media["reencoded"], ffmpeg_executable=_ffmpeg(), top=5)
    hflip = match_fingerprint(db_path, media["hflip"], ffmpeg_executable=_ffmpeg(), top=5)
    independent = match_fingerprint(db_path, media["different"], ffmpeg_executable=_ffmpeg(), top=5)

    assert exact[0]["id"] == "original"
    assert exact[0]["similarity"] == 1.0
    assert reencoded[0]["id"] == "original"
    assert 0.7 <= reencoded[0]["similarity"] <= 1.0
    assert hflip[0]["id"] == "original"
    assert 0.7 <= hflip[0]["similarity"] <= 1.0
    assert independent[0]["id"] == "original"
    assert 0.0 <= independent[0]["similarity"] <= 0.3


def test_match_chooses_correct_top_one_among_several_originals(
    media: dict[str, Path], tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    for record_id, key in (
        ("orig", "original"),
        ("bars", "different"),
        ("alt", "different2"),
    ):
        add_fingerprint(db_path, record_id, media[key], ffmpeg_executable=_ffmpeg())

    matches = match_fingerprint(db_path, media["reencoded"], ffmpeg_executable=_ffmpeg(), top=5)

    assert matches[0]["id"] == "orig"
    assert 0.7 <= matches[0]["similarity"] <= 1.0
    assert [item["similarity"] for item in matches] == sorted(
        (item["similarity"] for item in matches), reverse=True
    )
    assert len({item["id"] for item in matches}) == len(matches)


def test_quiet_and_missing_audio_are_ignored_consistently(
    media: dict[str, Path], tmp_path: Path
) -> None:
    silent_db = tmp_path / "silent.db"
    add_fingerprint(silent_db, "mute", media["silent"], ffmpeg_executable=_ffmpeg())

    exact = match_fingerprint(silent_db, media["silent"], ffmpeg_executable=_ffmpeg(), top=5)
    transformed = match_fingerprint(
        silent_db, media["silent_transformed"], ffmpeg_executable=_ffmpeg(), top=5
    )
    original_db = tmp_path / "original.db"
    add_fingerprint(original_db, "orig", media["original"], ffmpeg_executable=_ffmpeg())
    original_vs_silent = match_fingerprint(
        original_db, media["silent"], ffmpeg_executable=_ffmpeg(), top=5
    )

    assert exact[0]["similarity"] == 1.0
    assert transformed[0]["id"] == "mute"
    assert 0.7 <= transformed[0]["similarity"] <= 1.0
    assert original_vs_silent[0]["id"] == "orig"
    assert 0.7 <= original_vs_silent[0]["similarity"] <= 1.0


def test_decode_failure_does_not_corrupt_existing_database(
    media: dict[str, Path], tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    add_fingerprint(db_path, "original", media["original"], ffmpeg_executable=_ffmpeg())
    connection = sqlite3.connect(db_path)
    try:
        before = connection.execute("SELECT COUNT(*) FROM fingerprints").fetchone()
        buckets_before = connection.execute("SELECT COUNT(*) FROM fingerprint_buckets").fetchone()
    finally:
        connection.close()

    with pytest.raises(MediaAnalysisError):
        add_fingerprint(db_path, "broken", media["broken"], ffmpeg_executable=_ffmpeg())
    with pytest.raises(MediaAnalysisError):
        match_fingerprint(db_path, media["broken"], ffmpeg_executable=_ffmpeg(), top=5)

    connection = sqlite3.connect(db_path)
    try:
        after = connection.execute("SELECT COUNT(*) FROM fingerprints").fetchone()
        buckets_after = connection.execute("SELECT COUNT(*) FROM fingerprint_buckets").fetchone()
        bad = connection.execute("SELECT id FROM fingerprints WHERE id = ?", ("broken",)).fetchone()
    finally:
        connection.close()
    assert before == after
    assert buckets_before == buckets_after
    assert bad is None

    new_db = tmp_path / "new.db"
    with pytest.raises(MediaAnalysisError):
        add_fingerprint(new_db, "broken", media["broken"], ffmpeg_executable=_ffmpeg())
    assert not new_db.exists()


def test_remove_existing_and_missing_id_and_errors(media: dict[str, Path], tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    add_fingerprint(db_path, "original", media["original"], ffmpeg_executable=_ffmpeg())

    remove_fingerprint(db_path, "original")
    remove_fingerprint(db_path, "original")

    matches = match_fingerprint(db_path, media["original"], ffmpeg_executable=_ffmpeg(), top=5)
    assert matches == []
    with pytest.raises(RegistryError):
        remove_fingerprint(tmp_path / "missing.db", "original")


def test_matching_thousand_records_stays_fast(media: dict[str, Path], tmp_path: Path) -> None:
    db_path = tmp_path / "large.db"
    target = extract_fingerprint(media["original"], ffmpeg_executable=_ffmpeg())
    add_fingerprint(db_path, "target", media["original"], ffmpeg_executable=_ffmpeg())
    generator = np.random.default_rng(42)
    connection = sqlite3.connect(db_path)
    try:
        with connection:
            for index in range(999):
                patterns = generator.normal(size=(2, 16))
                patterns /= np.linalg.norm(patterns, axis=1, keepdims=True)
                synthetic = MediaFingerprint(
                    format_version=1,
                    sha256=f"{index + 1:064x}",
                    patterns=patterns,
                    colors=generator.uniform(0.0, 255.0, size=(2, 3)),
                    contrast=generator.uniform(0.0, 100.0, size=(2,)),
                    audio=None,
                )
                signature, buckets = build_signature(synthetic)
                record_id = f"clip-{index:04d}"
                connection.execute(
                    "INSERT INTO fingerprints "
                    "(id, format_version, sha256, signature, fingerprint) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        record_id,
                        1,
                        synthetic.sha256,
                        signature,
                        encode_fingerprint(synthetic),
                    ),
                )
                connection.executemany(
                    "INSERT INTO fingerprint_buckets (fingerprint_id, bucket) VALUES (?, ?)",
                    [(record_id, bucket) for bucket in buckets],
                )
    finally:
        connection.close()
    assert target.sha256 != f"{1:064x}"

    started = time.monotonic()
    matches = match_fingerprint(db_path, media["reencoded"], ffmpeg_executable=_ffmpeg(), top=5)
    elapsed = time.monotonic() - started

    assert elapsed < 5.0
    assert matches[0]["id"] == "target"
    assert 0.7 <= matches[0]["similarity"] <= 1.0
