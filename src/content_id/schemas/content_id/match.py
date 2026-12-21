"""Response schema for the content-id registry match contract."""

from __future__ import annotations

from typing import TypedDict


class MatchItem(TypedDict):
    """One stored fingerprint matched against a candidate."""

    id: str
    similarity: float


class MatchResponse(TypedDict):
    """Structured match result matching schema version 1 of the match contract."""

    schema_version: int
    available: bool
    checked: bool
    matches: list[MatchItem]
    reason: str | None
