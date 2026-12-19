"""Response schema for the content-id CLI contract."""

from __future__ import annotations

from typing import TypedDict


class CheckResponse(TypedDict):
    """Response object matching schema version 1 of the CLI contract."""

    schema_version: int
    available: bool
    checked: bool
    similarity: float | None
    reason: str | None
