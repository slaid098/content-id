"""Command-line interface for the Content ID stub."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

STUB_REASON = "content_id_engine_not_connected"


def stub_response() -> dict[str, Any]:
    """Return the honest stub response for an unconnected Content ID engine.

    Returns:
        Response object matching schema version 1 of the CLI contract.
    """
    return {
        "schema_version": 1,
        "available": False,
        "checked": False,
        "similarity": None,
        "reason": STUB_REASON,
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


def _format_human(response: dict[str, Any]) -> str:
    similarity = "null" if response["similarity"] is None else str(response["similarity"])
    reason = "null" if response["reason"] is None else response["reason"]
    available = str(response["available"]).lower()
    checked = str(response["checked"]).lower()
    return (
        f"content-id: available={available} checked={checked} "
        f"similarity={similarity} reason={reason}"
    )


def _run_check(args: argparse.Namespace) -> int:
    errors = [
        error
        for label, raw_path in (
            ("original", args.original),
            ("candidate", args.candidate),
        )
        if (error := _validate_path(label, raw_path)) is not None
    ]
    if errors:
        for error in errors:
            print(f"content-id: error: {error}", file=sys.stderr)
        return 2

    response = stub_response()
    if args.json:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_human(response))
    return 0


def build_parser() -> argparse.ArgumentParser:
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the content-id CLI.

    Args:
        argv: Optional argument list; defaults to `sys.argv[1:]`.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)
