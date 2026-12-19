import os
from pathlib import Path

import pytest

from content_id.cli import main

STUB_JSON = (
    '{"schema_version":1,"available":false,"checked":false,'
    '"similarity":null,"reason":"content_id_engine_not_connected"}'
)


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    original = tmp_path / "original.mp4"
    candidate = tmp_path / "candidate.mp4"
    original.write_bytes(b"stub")
    candidate.write_bytes(b"")
    return original, candidate


def test_main_json_returns_stub_and_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original, candidate = _write_pair(tmp_path)

    result = main(["check", "--original", str(original), "--candidate", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == STUB_JSON + "\n"
    assert captured.err == ""


def test_main_human_returns_single_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    original, candidate = _write_pair(tmp_path)

    result = main(["check", "--original", str(original), "--candidate", str(candidate)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert len(lines) == 1
    assert lines[0] == (
        "content-id: available=false checked=false similarity=null "
        "reason=content_id_engine_not_connected"
    )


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
