"""Unit tests for the content-id registry CLI commands."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from content_id.cli import main
from content_id.exceptions.cli import MediaAnalysisError
from content_id.exceptions.registry import RegistryError

cli_main = importlib.import_module("content_id.cli.main")

UNAVAILABLE_MATCH_JSON = (
    '{"schema_version":1,"available":false,"checked":false,"matches":[],'
    '"reason":"ffmpeg_not_available"}'
)


def _write_file(path: Path, content: bytes = b"file") -> Path:
    path.write_bytes(content)
    return path


def _match_args(tmp_path: Path, *extra: str) -> list[str]:
    db_path = _write_file(tmp_path / "registry.db", b"placeholder")
    candidate = _write_file(tmp_path / "candidate.mp4")
    return ["match", "--db", str(db_path), "--file", str(candidate), *extra]


@pytest.mark.parametrize(
    ("matches", "expected"),
    [
        (
            [{"id": "first", "similarity": 0.95}, {"id": "second", "similarity": 0.5}],
            '{"schema_version":1,"available":true,"checked":true,"matches":'
            '[{"id":"first","similarity":0.95},{"id":"second","similarity":0.5}],'
            '"reason":null}\n',
        ),
        (
            [],
            '{"schema_version":1,"available":true,"checked":true,"matches":[],"reason":null}\n',
        ),
    ],
)
def test_match_json_prints_exact_compact_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    matches: list[dict[str, object]],
    expected: str,
) -> None:
    calls: list[tuple[Path, Path, str, int]] = []
    monkeypatch.setattr(cli_main, "validate_database", lambda _path: None)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "match_fingerprint",
        lambda db, candidate, *, ffmpeg_executable, top: (
            calls.append((db, candidate, ffmpeg_executable, top)) or matches
        ),
    )

    result = main(_match_args(tmp_path, "--json"))

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == expected
    assert calls[0][2:] == ("/opt/ffmpeg", 5)


def test_match_human_line_formats_top_and_empty_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_main, "validate_database", lambda _path: None)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "match_fingerprint",
        lambda *_args, **_kwargs: [{"id": "clip", "similarity": 0.75}],
    )

    result = main(_match_args(tmp_path, "--top", "3"))
    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == (
        "content-id: available=true checked=true matches=1 top=clip:0.75 reason=null\n"
    )

    monkeypatch.setattr(cli_main, "match_fingerprint", lambda *_args, **_kwargs: [])
    result = main(_match_args(tmp_path))
    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == ("content-id: available=true checked=true matches=0 top=- reason=null\n")


def test_match_unavailable_ffmpeg_prints_exact_json_and_human(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli_main, "validate_database", lambda _path: None)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)

    result = main(_match_args(tmp_path, "--json"))
    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == UNAVAILABLE_MATCH_JSON + "\n"

    result = main(_match_args(tmp_path))
    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == (
        "content-id: available=false checked=false matches=0 top=- reason=ffmpeg_not_available\n"
    )


@pytest.mark.parametrize("error_type", [MediaAnalysisError, RegistryError])
def test_match_decode_and_registry_errors_map_to_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error_type: type[Exception],
) -> None:
    monkeypatch.setattr(cli_main, "validate_database", lambda _path: None)
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")

    def fail(*_args: object, **_kwargs: object) -> object:
        raise error_type("broken media or database")

    monkeypatch.setattr(cli_main, "match_fingerprint", fail)

    result = main(_match_args(tmp_path, "--json"))

    captured = capsys.readouterr()
    assert result == (1 if error_type is MediaAnalysisError else 2)
    assert captured.out == ""
    assert "content-id: error: broken media or database" in captured.err
    assert "Traceback" not in captured.err


def test_match_broken_database_is_rejected_before_ffmpeg_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken_db = _write_file(tmp_path / "registry.db", b"not a sqlite database")
    candidate = _write_file(tmp_path / "candidate.mp4")

    def unexpected() -> str:
        raise AssertionError("ffmpeg must not be resolved for an invalid database")

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", unexpected)

    result = main(["match", "--db", str(broken_db), "--file", str(candidate), "--json"])

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert captured.err.startswith("content-id: error: ")
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("bad_top", ["0", "-2", "abc"])
def test_match_invalid_top_is_argument_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_top: str,
) -> None:
    def unexpected() -> str:
        raise AssertionError("ffmpeg must not be resolved for invalid arguments")

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", unexpected)

    result = main(_match_args(tmp_path, "--top", bad_top, "--json"))

    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "content-id: error: --top must be a positive integer" in captured.err
    assert "Traceback" not in captured.err


def test_match_missing_database_and_bad_candidate_are_argument_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate = _write_file(tmp_path / "candidate.mp4")
    result = main(
        [
            "match",
            "--db",
            str(tmp_path / "missing.db"),
            "--file",
            str(candidate),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "database path does not exist" in captured.err

    db_path = _write_file(tmp_path / "registry.db", b"placeholder")
    result = main(["match", "--db", str(db_path), "--file", str(tmp_path), "--json"])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "candidate path is not a file" in captured.err


def test_index_add_success_and_error_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    media = _write_file(tmp_path / "media.mp4")
    db_path = tmp_path / "registry.db"
    calls: list[tuple[Path, str, Path, str]] = []
    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")
    monkeypatch.setattr(
        cli_main,
        "add_fingerprint",
        lambda db, record_id, file_path, *, ffmpeg_executable: calls.append(
            (db, record_id, file_path, ffmpeg_executable)
        ),
    )

    result = main(["index", "add", "--db", str(db_path), "--id", "clip", "--file", str(media)])

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == "content-id: indexed id=clip\n"
    assert captured.err == ""
    assert calls == [(db_path, "clip", media, "/opt/ffmpeg")]

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: None)
    result = main(["index", "add", "--db", str(db_path), "--id", "clip", "--file", str(media)])
    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("content-id: error:")
    assert not db_path.exists()

    monkeypatch.setattr(cli_main, "resolve_ffmpeg", lambda: "/opt/ffmpeg")

    def fail_decode(*_args: object, **_kwargs: object) -> None:
        raise MediaAnalysisError("cannot decode video file")

    monkeypatch.setattr(cli_main, "add_fingerprint", fail_decode)
    result = main(["index", "add", "--db", str(db_path), "--id", "clip", "--file", str(media)])
    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert "cannot decode video file" in captured.err

    def fail_registry(*_args: object, **_kwargs: object) -> None:
        raise RegistryError("cannot write registry database")

    monkeypatch.setattr(cli_main, "add_fingerprint", fail_registry)
    result = main(["index", "add", "--db", str(db_path), "--id", "clip", "--file", str(media)])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "cannot write registry database" in captured.err


def test_index_add_argument_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    media = _write_file(tmp_path / "media.mp4")
    result = main(
        [
            "index",
            "add",
            "--db",
            str(tmp_path / "missing-parent" / "registry.db"),
            "--id",
            "   ",
            "--file",
            str(tmp_path / "missing.mp4"),
        ]
    )
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 3
    assert all(line.startswith("content-id: error: ") for line in lines)
    assert any("id must not be empty" in line for line in lines)
    assert any("file path does not exist" in line for line in lines)
    assert any("parent directory does not exist" in line for line in lines)

    result = main(
        [
            "index",
            "add",
            "--db",
            str(tmp_path),
            "--id",
            "clip",
            "--file",
            str(media),
        ]
    )
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "database path is not a file" in captured.err


def test_index_remove_success_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = _write_file(tmp_path / "registry.db", b"placeholder")
    calls: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        cli_main,
        "remove_fingerprint",
        lambda db, record_id: calls.append((db, record_id)),
    )

    result = main(["index", "remove", "--db", str(db_path), "--id", "clip"])
    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == "content-id: removed id=clip\n"
    assert captured.err == ""
    assert calls == [(db_path, "clip")]

    def fail_registry(*_args: object, **_kwargs: object) -> None:
        raise RegistryError("database is not a content-id registry")

    monkeypatch.setattr(cli_main, "remove_fingerprint", fail_registry)
    result = main(["index", "remove", "--db", str(db_path), "--id", "clip"])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "database is not a content-id registry" in captured.err

    result = main(["index", "remove", "--db", str(db_path), "--id", "  "])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "id must not be empty" in captured.err

    result = main(["index", "remove", "--db", str(tmp_path / "missing.db"), "--id", "clip"])
    captured = capsys.readouterr()
    assert result == 2
    assert captured.out == ""
    assert "database path does not exist" in captured.err
