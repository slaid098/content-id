"""Unit tests for the content-id judge subcommand contract."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from content_id.cli import main
from content_id.exceptions.cli import MediaAnalysisError
from content_id.judge import unavailable_verdict

cli_main = importlib.import_module("content_id.cli.main")

BOTH_FAILURES_JSON = (
    '{"schema_version":1,"judge_version":"2026-12-21.1","available":true,"checked":true,'
    '"passed":false,"failures":['
    '{"code":"video_fingerprint_match","message":"video fingerprint matched reference"},'
    '{"code":"audio_fingerprint_match","message":"audio fingerprint matched reference"}'
    '],"reason":null}'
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


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    original = tmp_path / "original.mp4"
    candidate = tmp_path / "candidate.mp4"
    original.write_bytes(b"first")
    candidate.write_bytes(b"second")
    return original, candidate


def _verdict(*, passed: bool, failures: list[dict[str, str]] | None = None) -> dict:
    return {
        "schema_version": 1,
        "judge_version": "2026-12-21.1",
        "available": True,
        "checked": True,
        "passed": passed,
        "failures": failures or [],
        "reason": None,
    }


def test_judge_json_prints_compact_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    calls: list[tuple[Path, Path, str]] = []
    failures = [
        {"code": "video_fingerprint_match", "message": "video fingerprint matched reference"},
        {"code": "audio_fingerprint_match", "message": "audio fingerprint matched reference"},
    ]

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "judge_video_files",
        lambda first, second, *, ffmpeg_executable: (
            calls.append((first, second, ffmpeg_executable))
            or _verdict(passed=False, failures=failures)
        ),
    )

    result = main(["judge", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == BOTH_FAILURES_JSON + "\n"
    assert calls == [(original, candidate, "/opt/ffmpeg")]


def test_judge_human_prints_single_line_with_failure_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    failures = [
        {"code": "video_fingerprint_match", "message": "video fingerprint matched reference"},
        {"code": "audio_fingerprint_match", "message": "audio fingerprint matched reference"},
    ]
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "judge_video_files",
        lambda *_args, **_kwargs: _verdict(passed=False, failures=failures),
    )

    result = main(["judge", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == BOTH_FAILURES_HUMAN + "\n"


def test_judge_passing_verdict_prints_empty_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "judge_video_files",
        lambda *_args, **_kwargs: _verdict(passed=True),
    )

    result = main(["judge", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == (
        "content-id: available=true checked=true passed=true failures=[] "
        "judge_version=2026-12-21.1 reason=null\n"
    )


def test_judge_unavailable_prints_exact_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)

    result = main(["judge", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == UNAVAILABLE_JSON + "\n"
    assert captured.err == ""


def test_judge_unavailable_prints_exact_human_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)

    result = main(["judge", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == UNAVAILABLE_HUMAN + "\n"
    assert captured.err == ""
    assert unavailable_verdict()["passed"] is None


def test_judge_decode_error_returns_one_without_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")

    def fail(*_args: object, **_kwargs: object) -> object:
        raise MediaAnalysisError("cannot decode video file")

    monkeypatch.setattr(cli_main, "judge_video_files", fail)

    result = main(["judge", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "content-id: error: cannot decode video file" in captured.err
    assert "Traceback" not in captured.err


def test_judge_missing_paths_report_argument_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = main(
        [
            "judge",
            "--original",
            str(tmp_path / "missing-original.mp4"),
            "--candidate",
            str(tmp_path / "missing-candidate.mp4"),
        ]
    )

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 2
    assert all(line.startswith("content-id: error: ") for line in lines)
    assert "does not exist" in captured.err


def test_judge_missing_required_argument_exits_with_code_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["judge", "--original", str(tmp_path / "original.mp4")])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert captured.out == ""
    assert "required" in captured.err
