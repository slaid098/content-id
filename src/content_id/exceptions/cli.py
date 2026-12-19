"""Errors reported by the content-id CLI."""

from __future__ import annotations

from collections.abc import Sequence


class CliArgumentError(Exception):
    """Invalid CLI path arguments that must be reported to stderr."""

    def __init__(self, messages: Sequence[str]) -> None:
        """Initialize the error with user-facing messages."""
        self.messages = tuple(messages)
        super().__init__("; ".join(self.messages))


class MediaAnalysisError(Exception):
    """A media file cannot be decoded or analyzed by the comparison engine."""
