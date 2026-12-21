"""End-to-end contract tests for the content-id judge subcommand."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

BOTH_FAILURES_JSON = (
    '{"schema_version":1,"judge_version":"2026-12-21.1","available":true,"checked":true,'
    '"passed":false,"failures":['
    '{"code":"video_fingerprint_match","message":"video fingerprint matched reference"},'
    '{"code":"audio_fingerprint_match","message":"audio fingerprint matched reference"}'
    '],"reason":null}'
)
PASSED_JSON = (
    '{"schema_version":1,"judge_version":"2026-12-21.1","available":true,"checked":true,'
    '"passed":true,"failures":[],"reason":null}'
)
UNAVAILABLE_JSON = (
    '{"schema_version":1,"judge_version":"2026-12-21.1","available":false,"checked":false,'
    '"passed":null,"failures":[],"reason":"ffmpeg_not_available"}'
)
BOTH_FAILURES_HUMAN = (
    "content-id: available=true checked=true passed=false "
    "failures=video_fingerprint_match,audio_fingerprint_match "
    "judge_version=2026-12-21.1 reason=null"
)
UNAVAILABLE_HUMAN = (
    "content-id: available=false checked=false passed=null failures=[] "
    "judge_version=2026-12-21.1 reason=ffmpeg_not_available"
)


def test_identical_clip_prints_exact_json_via_both_entrypoints(
    entrypoint, judge_media, run_cli, parse_judge_json
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["identical"]),
        "--json",
    )

    assert result.stdout == BOTH_FAILURES_JSON + "\n"
    assert parse_judge_json(result) == {
        "schema_version": 1,
        "judge_version": "2026-12-21.1",
        "available": True,
        "checked": True,
        "passed": False,
        "failures": [
            {
                "code": "video_fingerprint_match",
                "message": "video fingerprint matched reference",
            },
            {
                "code": "audio_fingerprint_match",
                "message": "audio fingerprint matched reference",
            },
        ],
        "reason": None,
    }


def test_identical_clip_prints_exact_human_line(
    entrypoint, judge_media, run_cli, parse_human
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["identical"]),
    )

    assert parse_human(result) == BOTH_FAILURES_HUMAN


def test_independent_clip_passes_with_exact_json(
    entrypoint, judge_media, run_cli, parse_judge_json
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["different"]),
        "--json",
    )

    assert result.stdout == PASSED_JSON + "\n"
    payload = parse_judge_json(result)
    assert payload["passed"] is True
    assert payload["failures"] == []
    assert payload["reason"] is None


@pytest.mark.parametrize("candidate_key", ["silent", "video_only", "silent_track"])
def test_video_only_match_reports_only_video_code(
    entrypoint, judge_media, run_cli, parse_judge_json, candidate_key: str
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media[candidate_key]),
        "--json",
    )

    payload = parse_judge_json(result)
    assert payload["passed"] is False
    assert payload["failures"] == [
        {
            "code": "video_fingerprint_match",
            "message": "video fingerprint matched reference",
        }
    ]


def test_audio_only_match_reports_only_audio_code(
    entrypoint, judge_media, run_cli, parse_judge_json
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["audio_only"]),
        "--json",
    )

    payload = parse_judge_json(result)
    assert payload["passed"] is False
    assert payload["failures"] == [
        {
            "code": "audio_fingerprint_match",
            "message": "audio fingerprint matched reference",
        }
    ]


def test_missing_ffmpeg_prints_exact_unavailable_json(
    entrypoint, judge_media, run_cli, parse_judge_json, tmp_path: Path
) -> None:
    previous = os.environ.get("IMAGEIO_FFMPEG_EXE")
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["identical"]),
        "--json",
        extra_env={"IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing-ffmpeg")},
    )

    assert result.stdout == UNAVAILABLE_JSON + "\n"
    assert parse_judge_json(result) == {
        "schema_version": 1,
        "judge_version": "2026-12-21.1",
        "available": False,
        "checked": False,
        "passed": None,
        "failures": [],
        "reason": "ffmpeg_not_available",
    }
    assert os.environ.get("IMAGEIO_FFMPEG_EXE") == previous


def test_missing_ffmpeg_prints_exact_unavailable_human_line(
    entrypoint, judge_media, run_cli, parse_human, tmp_path: Path
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media["identical"]),
        extra_env={"IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing-ffmpeg")},
    )

    assert parse_human(result) == UNAVAILABLE_HUMAN


@pytest.mark.parametrize("broken_key", ["text", "random_bytes", "empty", "truncated"])
def test_broken_input_fails_with_decode_error(
    entrypoint, judge_media, run_cli, assert_error, broken_key: str
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["original"]),
        "--candidate",
        str(judge_media[broken_key]),
        "--json",
    )

    assert_error(result, returncode=1, message="cannot decode video file")


def test_identical_broken_file_fails_with_decode_error(
    entrypoint, judge_media, run_cli, assert_error
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(judge_media["random_bytes"]),
        "--candidate",
        str(judge_media["random_bytes"]),
        "--json",
    )

    assert_error(result, returncode=1, message="cannot decode video file")


def test_nonexistent_path_is_argument_error(
    entrypoint, judge_media, run_cli, assert_error, tmp_path: Path
) -> None:
    result = run_cli(
        entrypoint,
        "judge",
        "--original",
        str(tmp_path / "missing.mp4"),
        "--candidate",
        str(judge_media["original"]),
        "--json",
    )

    assert_error(result, returncode=2, message="original path does not exist")


@pytest.mark.parametrize("missing_flag", ["--original", "--candidate"])
def test_missing_required_flag_is_argument_error(
    entrypoint, judge_media, run_cli, assert_error, missing_flag: str
) -> None:
    present_flag = "--candidate" if missing_flag == "--original" else "--original"
    result = run_cli(
        entrypoint,
        "judge",
        present_flag,
        str(judge_media["original"]),
    )

    assert_error(
        result,
        returncode=2,
        message="required",
        prefix="content-id judge: error:",
    )
