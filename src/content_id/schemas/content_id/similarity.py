"""Schema for separate video and audio similarity scores."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimilarityScores:
    """Separate video and optional audio similarity scores for two files."""

    video: float
    audio: float | None
