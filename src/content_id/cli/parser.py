"""Argument parser construction for the content-id CLI."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping

_Handler = Callable[[argparse.Namespace], int]


def _add_check_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    handlers: Mapping[str, _Handler],
) -> None:
    """Register the check and judge subcommands."""
    for name, help_text in (
        ("check", "compare original and candidate paths"),
        ("judge", "produce a structured Content ID verdict"),
    ):
        parser = subparsers.add_parser(name, help=help_text)
        parser.add_argument("--original", required=True, help="path to the original video")
        parser.add_argument("--candidate", required=True, help="path to the candidate video")
        parser.add_argument(
            "--json",
            action="store_true",
            help="print the result as a single JSON object",
        )
        parser.set_defaults(handler=handlers[name])


def _add_registry_parsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    handlers: Mapping[str, _Handler],
) -> None:
    """Register the index add/remove and match subcommands."""
    index_parser = subparsers.add_parser("index", help="manage stored media fingerprints")
    index_subparsers = index_parser.add_subparsers(dest="index_command", required=True)
    add_parser = index_subparsers.add_parser("add", help="extract and upsert a fingerprint")
    add_parser.add_argument("--db", required=True, help="path to the SQLite registry database")
    add_parser.add_argument("--id", required=True, help="identifier of the stored fingerprint")
    add_parser.add_argument("--file", required=True, help="path to the media file")
    add_parser.set_defaults(handler=handlers["index_add"])
    remove_parser = index_subparsers.add_parser("remove", help="remove a stored fingerprint")
    remove_parser.add_argument("--db", required=True, help="path to the SQLite registry database")
    remove_parser.add_argument("--id", required=True, help="identifier to remove")
    remove_parser.set_defaults(handler=handlers["index_remove"])
    match_parser = subparsers.add_parser("match", help="match a file against stored fingerprints")
    match_parser.add_argument("--db", required=True, help="path to the SQLite registry database")
    match_parser.add_argument("--file", required=True, help="path to the candidate media file")
    match_parser.add_argument("--top", default="5", help="maximum number of matches")
    match_parser.add_argument(
        "--json",
        action="store_true",
        help="print the result as a single JSON object",
    )
    match_parser.set_defaults(handler=handlers["match"])


def build_parser(handlers: Mapping[str, _Handler]) -> argparse.ArgumentParser:
    """Build the content-id parser with all subcommands wired to handlers.

    Args:
        handlers: Mapping of subcommand keys to their handler callables.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(prog="content-id")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_check_parsers(subparsers, handlers)
    _add_registry_parsers(subparsers, handlers)
    return parser
