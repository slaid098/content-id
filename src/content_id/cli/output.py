"""Human-readable and compact JSON output formatting for the CLI."""

from __future__ import annotations

import json
import sys

from content_id.schemas.content_id.match import MatchResponse
from content_id.schemas.content_id.response import CheckResponse
from content_id.schemas.content_id.verdict import JudgeResponse


def print_error(message: str) -> None:
    """Print one CLI error line to stderr."""
    print(f"content-id: error: {message}", file=sys.stderr)


def _format_check_human(response: CheckResponse) -> str:
    """Format a check response as a single human-readable line."""
    similarity = "null" if response["similarity"] is None else str(response["similarity"])
    reason = "null" if response["reason"] is None else response["reason"]
    available = str(response["available"]).lower()
    checked = str(response["checked"]).lower()
    return (
        f"content-id: available={available} checked={checked} "
        f"similarity={similarity} reason={reason}"
    )


def emit_check(response: CheckResponse, *, json_output: bool) -> None:
    """Print a check response in the requested output format."""
    if json_output:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_check_human(response))


def _format_judge_human(response: JudgeResponse) -> str:
    """Format a judge response as a single human-readable line."""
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


def emit_judge(response: JudgeResponse, *, json_output: bool) -> None:
    """Print a judge response in the requested output format."""
    if json_output:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_judge_human(response))


def _format_match_human(response: MatchResponse) -> str:
    """Format a registry match response as a single human-readable line."""
    matches = response["matches"]
    top = "-" if not matches else f"{matches[0]['id']}:{matches[0]['similarity']}"
    reason = "null" if response["reason"] is None else response["reason"]
    available = str(response["available"]).lower()
    checked = str(response["checked"]).lower()
    return (
        f"content-id: available={available} checked={checked} "
        f"matches={len(matches)} top={top} reason={reason}"
    )


def emit_match(response: MatchResponse, *, json_output: bool) -> None:
    """Print a registry match response in the requested output format."""
    if json_output:
        print(json.dumps(response, separators=(",", ":")))
    else:
        print(_format_match_human(response))
