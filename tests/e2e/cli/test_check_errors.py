"""End-to-end error-contract tests for content-id check."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("broken_key", ["text", "random_bytes", "empty", "truncated"])
def test_broken_input_fails_with_decode_error(
    entrypoint, e2e_media, run_cli, assert_error, broken_key: str
) -> None:
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(e2e_media["original"]),
        "--candidate",
        str(e2e_media[broken_key]),
        "--json",
    )

    assert_error(result, returncode=1, message="cannot decode video file")


def test_nonexistent_path_is_argument_error(
    entrypoint, e2e_media, run_cli, assert_error, tmp_path: Path
) -> None:
    missing = tmp_path / "missing.mp4"
    result = run_cli(
        entrypoint,
        "check",
        "--original",
        str(missing),
        "--candidate",
        str(e2e_media["original"]),
        "--json",
    )

    assert_error(result, returncode=2, message="original path does not exist")


def _run_missing_flag_case(entrypoint, e2e_media, run_cli, missing_flag: str):
    present_flag = "--candidate" if missing_flag == "--original" else "--original"
    return run_cli(
        entrypoint,
        "check",
        present_flag,
        str(e2e_media["original"]),
        "--json",
    )


@pytest.mark.parametrize("missing_flag", ["--original", "--candidate"])
def test_missing_required_flag_current_argparse_contract(
    entrypoint, e2e_media, run_cli, missing_flag: str
) -> None:
    result = _run_missing_flag_case(entrypoint, e2e_media, run_cli, missing_flag)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "content-id check: error:" in result.stderr
    assert "required" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known contract mismatch in issue #8: argparse subparser prints "
        "'content-id check: error:', while the issue requires 'content-id: error:'; "
        "src/content_id must stay untouched in this issue"
    ),
)
@pytest.mark.parametrize("missing_flag", ["--original", "--candidate"])
def test_missing_required_flag_is_argument_error(
    entrypoint, e2e_media, run_cli, assert_error, missing_flag: str
) -> None:
    result = _run_missing_flag_case(entrypoint, e2e_media, run_cli, missing_flag)

    assert_error(result, returncode=2, message="required")
