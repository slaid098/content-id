"""Command-line interface for Content ID similarity checks."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from content_id.cli.output import emit_check, emit_judge, emit_match, print_error
from content_id.cli.parser import build_parser
from content_id.cli.validation import (
    parse_top,
    validate_database_parent,
    validate_id,
    validate_path,
)
from content_id.constants.cli import FFMPEG_UNAVAILABLE_REASON, MATCH_SCHEMA_VERSION
from content_id.exceptions.cli import MediaAnalysisError
from content_id.exceptions.registry import RegistryError
from content_id.judge import judge_video_files, unavailable_verdict
from content_id.registry import (
    add_fingerprint,
    match_fingerprint,
    remove_fingerprint,
    validate_database,
)
from content_id.schemas.content_id.match import MatchItem, MatchResponse
from content_id.schemas.content_id.response import CheckResponse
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


def _unavailable_match_response() -> MatchResponse:
    """Return the unavailable match response when FFmpeg is missing."""
    return {
        "schema_version": MATCH_SCHEMA_VERSION,
        "available": False,
        "checked": False,
        "matches": [],
        "reason": FFMPEG_UNAVAILABLE_REASON,
    }


def _checked_match_response(matches: list[MatchItem]) -> MatchResponse:
    """Return a successful match response with sorted matches."""
    return {
        "schema_version": MATCH_SCHEMA_VERSION,
        "available": True,
        "checked": True,
        "matches": matches,
        "reason": None,
    }


def _report_errors(errors: Sequence[str]) -> None:
    """Print all CLI argument error messages to stderr."""
    for message in errors:
        print_error(message)


def _check_path_errors(args: argparse.Namespace) -> list[str]:
    """Collect path validation errors for the check and judge commands."""
    return [
        error
        for label, raw_path in (
            ("original", args.original),
            ("candidate", args.candidate),
        )
        if (error := validate_path(label, raw_path)) is not None
    ]


def _run_check(args: argparse.Namespace) -> int:
    errors = _check_path_errors(args)
    if errors:
        _report_errors(errors)
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        emit_check(_unavailable_response(), json_output=args.json)
        return 0

    try:
        similarity = compare_video_files(
            Path(args.original),
            Path(args.candidate),
            ffmpeg_executable=ffmpeg,
        )
    except MediaAnalysisError as error:
        print_error(str(error))
        return 1

    emit_check(_checked_response(similarity), json_output=args.json)
    return 0


def _run_judge(args: argparse.Namespace) -> int:
    errors = _check_path_errors(args)
    if errors:
        _report_errors(errors)
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        emit_judge(unavailable_verdict(), json_output=args.json)
        return 0

    try:
        verdict = judge_video_files(
            Path(args.original),
            Path(args.candidate),
            ffmpeg_executable=ffmpeg,
        )
    except MediaAnalysisError as error:
        print_error(str(error))
        return 1

    emit_judge(verdict, json_output=args.json)
    return 0


def _run_index_add(args: argparse.Namespace) -> int:
    errors = [
        error
        for error in (
            validate_id(args.id),
            validate_path("file", args.file),
            validate_database_parent(args.db),
        )
        if error is not None
    ]
    if errors:
        _report_errors(errors)
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        print_error("ffmpeg is not available")
        return 1

    try:
        add_fingerprint(
            Path(args.db),
            args.id,
            Path(args.file),
            ffmpeg_executable=ffmpeg,
        )
    except MediaAnalysisError as error:
        print_error(str(error))
        return 1
    except RegistryError as error:
        print_error(str(error))
        return 2

    print(f"content-id: indexed id={args.id}")
    return 0


def _run_index_remove(args: argparse.Namespace) -> int:
    errors = [
        error
        for error in (validate_id(args.id), validate_path("database", args.db))
        if error is not None
    ]
    if errors:
        _report_errors(errors)
        return 2

    try:
        remove_fingerprint(Path(args.db), args.id)
    except RegistryError as error:
        print_error(str(error))
        return 2

    print(f"content-id: removed id={args.id}")
    return 0


def _run_match(args: argparse.Namespace) -> int:
    errors = [
        error
        for error in (
            validate_path("database", args.db),
            validate_path("candidate", args.file),
        )
        if error is not None
    ]
    top, top_error = parse_top(args.top)
    if top_error is not None:
        errors.append(top_error)
    if errors:
        _report_errors(errors)
        return 2

    try:
        validate_database(Path(args.db))
    except RegistryError as error:
        print_error(str(error))
        return 2

    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        emit_match(_unavailable_match_response(), json_output=args.json)
        return 0

    try:
        matches = match_fingerprint(
            Path(args.db),
            Path(args.file),
            ffmpeg_executable=ffmpeg,
            top=cast(int, top),
        )
    except MediaAnalysisError as error:
        print_error(str(error))
        return 1
    except RegistryError as error:
        print_error(str(error))
        return 2

    emit_match(_checked_match_response(matches), json_output=args.json)
    return 0


def _handlers() -> dict[str, Callable[[argparse.Namespace], int]]:
    """Return the CLI handler table keyed by subcommand."""
    return {
        "check": _run_check,
        "judge": _run_judge,
        "index_add": _run_index_add,
        "index_remove": _run_index_remove,
        "match": _run_match,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the content-id CLI.

    Args:
        argv: Optional argument list; defaults to `sys.argv[1:]`.

    Returns:
        Process exit code.
    """
    parser = build_parser(_handlers())
    args = parser.parse_args(argv)
    handler = cast(Callable[[argparse.Namespace], int], args.handler)
    return handler(args)
