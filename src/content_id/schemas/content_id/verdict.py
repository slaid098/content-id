"""Response schema for the content-id judge contract."""

from __future__ import annotations

from typing import TypedDict


class JudgeFailure(TypedDict):
    """Machine-readable reason why a candidate matched the reference."""

    code: str
    message: str


class JudgeResponse(TypedDict):
    """Structured verdict matching schema version 1 of the judge contract."""

    schema_version: int
    judge_version: str
    available: bool
    checked: bool
    passed: bool | None
    failures: list[JudgeFailure]
    reason: str | None
