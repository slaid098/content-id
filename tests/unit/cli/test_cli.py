import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

STUB_JSON = (
    '{"schema_version":1,"available":false,"checked":false,'
    '"similarity":null,"reason":"content_id_engine_not_connected"}'
)


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-m", "content_id", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_pair(tmp_path: Path) -> tuple[Path, Path]:
    original = tmp_path / "original.mp4"
    candidate = tmp_path / "candidate.mp4"
    original.write_bytes(b"not a real video")
    candidate.write_bytes(b"")
    return original, candidate


def test_check_json_prints_exact_stub_and_exits_zero(tmp_path: Path) -> None:
    original, candidate = _make_pair(tmp_path)

    result = _run_cli(
        "check",
        "--original",
        str(original),
        "--candidate",
        str(candidate),
        "--json",
    )

    assert result.returncode == 0
    assert result.stdout == STUB_JSON + "\n"
    assert result.stderr == ""
    assert json.loads(result.stdout) == {
        "schema_version": 1,
        "available": False,
        "checked": False,
        "similarity": None,
        "reason": "content_id_engine_not_connected",
    }


def test_check_without_json_prints_human_readable_line(tmp_path: Path) -> None:
    original, candidate = _make_pair(tmp_path)

    result = _run_cli("check", "--original", str(original), "--candidate", str(candidate))

    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("content-id:")
    assert "available=false" in lines[0]
    assert "checked=false" in lines[0]
    assert "similarity=null" in lines[0]
    assert "reason=content_id_engine_not_connected" in lines[0]
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.stdout)


def test_check_accepts_relative_paths_with_spaces_and_dashes(tmp_path: Path) -> None:
    nested = tmp_path / "dir with space"
    nested.mkdir()
    original = nested / "a-b.mp4"
    candidate = nested / "c-d.mp4"
    original.write_bytes(b"")
    candidate.write_bytes(b"")

    result = _run_cli(
        "check",
        "--original",
        "dir with space/a-b.mp4",
        "--candidate",
        "dir with space/c-d.mp4",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert result.stdout == STUB_JSON + "\n"
    assert result.stderr == ""


@pytest.mark.parametrize("missing_which", ["original", "candidate", "both"])
def test_check_missing_file_fails_without_json(tmp_path: Path, missing_which: str) -> None:
    original, candidate = _make_pair(tmp_path)
    original_arg = (
        tmp_path / "missing-original.mp4" if missing_which in {"original", "both"} else original
    )
    candidate_arg = (
        tmp_path / "missing-candidate.mp4" if missing_which in {"candidate", "both"} else candidate
    )

    result = _run_cli(
        "check",
        "--original",
        str(original_arg),
        "--candidate",
        str(candidate_arg),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["check"],
        ["check", "--original", "only-original.mp4"],
        ["check", "--candidate", "only-candidate.mp4"],
        ["check", "--original", "a.mp4", "--candidate", "b.mp4", "--unknown"],
        ["unknown-command"],
    ],
)
def test_invalid_arguments_fail_without_stdout(args: list[str]) -> None:
    result = _run_cli(*args)

    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert "Traceback" not in result.stderr


def test_directory_path_fails_instead_of_accepting_it(tmp_path: Path) -> None:
    original, _ = _make_pair(tmp_path)

    result = _run_cli(
        "check",
        "--original",
        str(tmp_path),
        "--candidate",
        str(original),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert "Traceback" not in result.stderr
