"""End-to-end contract tests for content-id check success responses."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

IDENTICAL_JSON = (
    '{"schema_version":1,"available":true,"checked":true,"similarity":1.0,"reason":null}'
)
UNAVAILABLE_JSON = (
    '{"schema_version":1,"available":false,"checked":false,'
    '"similarity":null,"reason":"ffmpeg_not_available"}'
)


def test_identical_file_prints_exact_json_via_both_entrypoints(
    entrypoint, e2e_media, run_cli, parse_json
) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["identical"]),
        "--json",
    )

    assert result.stdout == IDENTICAL_JSON + "\n"
    assert parse_json(result) == {
        "schema_version": 1,
        "available": True,
        "checked": True,
        "similarity": 1.0,
        "reason": None,
    }


def test_reencoded_copy_is_reported_similar(entrypoint, e2e_media, run_cli, parse_json) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["reencoded"]),
        "--json",
    )

    payload = parse_json(result)
    assert payload["schema_version"] == 1
    assert payload["available"] is True
    assert payload["checked"] is True
    assert payload["reason"] is None
    similarity = payload["similarity"]
    assert isinstance(similarity, (int, float))
    assert math.isfinite(similarity)
    assert 0.7 <= similarity <= 1.0


def test_independent_clip_is_reported_different(entrypoint, e2e_media, run_cli, parse_json) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["different"]),
        "--json",
    )

    payload = parse_json(result)
    assert payload["schema_version"] == 1
    assert payload["available"] is True
    assert payload["checked"] is True
    assert payload["reason"] is None
    similarity = payload["similarity"]
    assert isinstance(similarity, (int, float))
    assert math.isfinite(similarity)
    assert 0.0 <= similarity <= 0.3


def test_reencoded_copy_without_audio_is_compared_by_video(
    entrypoint, e2e_media, run_cli, parse_json
) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["silent"]),
        "--json",
    )

    payload = parse_json(result)
    assert payload["available"] is True
    assert payload["checked"] is True
    assert payload["reason"] is None
    similarity = payload["similarity"]
    assert isinstance(similarity, (int, float))
    assert math.isfinite(similarity)
    assert 0.7 <= similarity <= 1.0


def test_identical_file_prints_human_line_via_both_entrypoints(
    entrypoint, e2e_media, run_cli, parse_human
) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["identical"]),
    )

    assert parse_human(result) == (
        "content-id: available=true checked=true similarity=1.0 reason=null"
    )


def test_missing_ffmpeg_prints_exact_unavailable_json(
    entrypoint, e2e_media, run_cli, parse_json, tmp_path: Path
) -> None:
    previous = os.environ.get("IMAGEIO_FFMPEG_EXE")
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["original"]),
        "--json",
        extra_env={"IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing-ffmpeg")},
    )

    assert result.stdout == UNAVAILABLE_JSON + "\n"
    assert parse_json(result) == {
        "schema_version": 1,
        "available": False,
        "checked": False,
        "similarity": None,
        "reason": "ffmpeg_not_available",
    }
    assert os.environ.get("IMAGEIO_FFMPEG_EXE") == previous


def test_missing_ffmpeg_prints_unavailable_human_line(
    entrypoint, e2e_media, run_cli, parse_human, tmp_path: Path
) -> None:
    previous = os.environ.get("IMAGEIO_FFMPEG_EXE")
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media["original"]),
        extra_env={"IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing-ffmpeg")},
    )

    assert parse_human(result) == (
        "content-id: available=false checked=false similarity=null reason=ffmpeg_not_available"
    )
    assert os.environ.get("IMAGEIO_FFMPEG_EXE") == previous
