import importlib
import os
from pathlib import Path

import pytest

from content_id.cli import main
from content_id.exceptions.cli import MediaAnalysisError

cli_main = importlib.import_module("content_id.cli.main")

UNAVAILABLE_JSON = (
    '{"schema_version":1,"available":false,"checked":false,'
    '"similarity":null,"reason":"ffmpeg_not_available"}'
)


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    original = tmp_path / "original.mp4"
    candidate = tmp_path / "candidate.mp4"
    original.write_bytes(b"first")
    candidate.write_bytes(b"second")
    return original, candidate


def test_main_json_returns_checked_similarity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    calls: list[tuple[Path, Path, str]] = []

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "compare_video_files",
        lambda first, second, *, ffmpeg_executable: (
            calls.append((first, second, ffmpeg_executable)) or 0.75
        ),
    )

    result = main(["check", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == (
        '{"schema_version":1,"available":true,"checked":true,"similarity":0.75,"reason":null}\n'
    )
    assert calls == [(original, candidate, "/opt/ffmpeg")]


def test_main_human_returns_single_line_with_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "compare_video_files",
        lambda *_args, **_kwargs: 0.25,
    )

    result = main(["check", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == "content-id: available=true checked=true similarity=0.25 reason=null\n"


def test_main_unavailable_backend_returns_honest_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)

    result = main(["check", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == UNAVAILABLE_JSON + "\n"
    assert captured.err == ""


def test_main_decode_error_returns_nonzero_without_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")

    def fail(*_args: object, **_kwargs: object) -> float:
        raise MediaAnalysisError("cannot decode video file")

    monkeypatch.setattr(cli_main, "compare_video_files", fail)

    result = main(["check", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "content-id: error: cannot decode video file" in captured.err
    assert "Traceback" not in captured.err


def test_main_missing_paths_reports_each_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = main(
        [
            "check",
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


def test_main_directory_path_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original, candidate = _write_pair(tmp_path)

    result = main(["check", "--original", str(tmp_path), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "is not a file" in captured.err
    assert original.exists()


def test_main_unreadable_path_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(os, "access", lambda *_args: False)

    result = main(["check", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "is not readable" in captured.err


def test_main_invalid_arguments_exit_without_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["unknown-command"])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert captured.out == ""
    assert captured.err.strip() != ""


def test_main_unavailable_human_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original, candidate = _write_pair(tmp_path)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)

    result = main(["check", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == (
        "content-id: available=false checked=false similarity=null reason=ffmpeg_not_available\n"
    )
    assert captured.err == ""
