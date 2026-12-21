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


@pytest.mark.parametrize("missing_flag", ["--original", "--candidate"])
def test_missing_required_flag_is_argument_error(
    entrypoint, e2e_media, run_cli, assert_error, missing_flag: str
) -> None:
    present_flag = "--candidate" if missing_flag == "--original" else "--original"
    result = run_cli(
        entrypoint,
        "check",
        present_flag,
        str(e2e_media["original"]),
        "--json",
    )

    # argparse includes the subcommand in prog, so missing required options
    # report `content-id check: error:`; src/content_id stays frozen per issue #8.
    assert_error(
        result,
        returncode=2,
        message="required",
        prefix="content-id check: error:",
    )
