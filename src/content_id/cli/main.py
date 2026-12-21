"""Command-line interface for Content ID similarity checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from content_id.constants.cli import FFMPEG_UNAVAILABLE_REASON
from content_id.exceptions.cli import CliArgumentError, MediaAnalysisError
from content_id.judge import judge_video_files, unavailable_verdict
from content_id.schemas.content_id.response import CheckResponse
from content_id.schemas.content_id.verdict import JudgeResponse
from content_id.similarity import compare_video_files, resolve_ffmpeg


def _unavailable_response() -> CheckResponse:
    """Return the honest response when the media backend is unavailable.

    Returns:
        Response object matching schema version 1 of the CLI contract.
    """
    return {
        "schema_version": 1,
        "available": False,
        "checked": False,
        "similarity": None,
        "reason": FFMPEG_UNAVAILABLE_REASON,
    }


def _checked_response(similarity: float) -> CheckResponse:
    """Return a successful comparison response."""
    return {
        "schema_version": 1,
        "available": True,
        "checked": True,
        "similarity": similarity,
        "reason": None,
    }


def _validate_path(label: str, raw_path: str) -> str | None:
    path = Path(raw_path)
    if not path.exists():
        return f"{label} path does not exist: {raw_path}"
    if not path.is_file():
        return f"{label} path is not a file: {raw_path}"
    if not os.access(path, os.R_OK):
        return f"{label} path is not readable: {raw_path}"
    return None


def _format_human(response: CheckResponse) -> str:
    similarity = "null" if response["similarity"] is None else str(response["similarity"])
    reason = "null" if response["reason"] is None else response["reason"]
    available = str(response["available"]).lower()
    checked = str(response["checked"]).lower()
    return (
        f"content-id: available={available} checked={checked} "
        f"similarity={similarity} reason={reason}"
    )


def _emit(response: CheckResponse, *, json_output: bool) -> None:
    """Print the response in the requested output format."""
    if json_output:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_human(response))


def _format_judge_human(response: JudgeResponse) -> str:
    passed = "null" if response["passed"] is None else str(response["passed"]).lower()
    failures = (
        ",".join(failure["code"] for failure in response["failures"])
        if response["failures"]
        else "[]"
    )
    reason = "null" if response["reason"] is None else response["reason"]
    available = str(response["available"]).lower()
    checked = str(response["checked"]).lower()
    return (
        f"content-id: available={available} checked={checked} passed={passed} "
        f"failures={failures} judge_version={response['judge_version']} reason={reason}"
    )


def _emit_judge(response: JudgeResponse, *, json_output: bool) -> None:
    """Print the judge verdict in the requested output format."""
    if json_output:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_judge_human(response))


def _validate_args(args: argparse.Namespace) -> None:
    errors = [
        error
        for label, raw_path in (
            ("original", args.original),
            ("candidate", args.candidate),
        )
        if (error := _validate_path(label, raw_path)) is not None
    ]
    if errors:
        raise CliArgumentError(errors)


def _paths_valid(args: argparse.Namespace) -> bool:
    """Validate input paths and report argument errors to stderr."""
    try:
        _validate_args(args)
    except CliArgumentError as error:
        for message in error.messages:
            print(f"content-id: error: {message}", file=sys.stderr)
        return False
    return True


def _run_check(args: argparse.Namespace) -> int:
    if not _paths_valid(args):
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        _emit(_unavailable_response(), json_output=args.json)
        return 0

    try:
        similarity = compare_video_files(
            Path(args.original),
            Path(args.candidate),
            ffmpeg_executable=ffmpeg,
        )
    except MediaAnalysisError as error:
        print(f"content-id: error: {error}", file=sys.stderr)
        return 1

    _emit(_checked_response(similarity), json_output=args.json)
    return 0


def _run_judge(args: argparse.Namespace) -> int:
    if not _paths_valid(args):
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        _emit_judge(unavailable_verdict(), json_output=args.json)
        return 0

    try:
        verdict = judge_video_files(
            Path(args.original),
            Path(args.candidate),
            ffmpeg_executable=ffmpeg,
        )
    except MediaAnalysisError as error:
        print(f"content-id: error: {error}", file=sys.stderr)
        return 1

    _emit_judge(verdict, json_output=args.json)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Build the content-id argument parser.

    Returns:
        Parser with the `check` subcommand.
    """
    parser = argparse.ArgumentParser(prog="content-id")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="compare original and candidate paths")
    check_parser.add_argument("--original", required=True, help="path to the original video")
    check_parser.add_argument("--candidate", required=True, help="path to the candidate video")
    check_parser.add_argument(
        "--json",
        action="store_true",
        help="print the result as a single JSON object",
    )
    check_parser.set_defaults(handler=_run_check)
    judge_parser = subparsers.add_parser("judge", help="produce a structured Content ID verdict")
    judge_parser.add_argument("--original", required=True, help="path to the original video")
    judge_parser.add_argument("--candidate", required=True, help="path to the candidate video")
    judge_parser.add_argument(
        "--json",
        action="store_true",
        help="print the verdict as a single JSON object",
    )
    judge_parser.set_defaults(handler=_run_judge)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the content-id CLI.

    Args:
        argv: Optional argument list; defaults to `sys.argv[1:]`.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = cast(Callable[[argparse.Namespace], int], args.handler)
    return handler(args)
