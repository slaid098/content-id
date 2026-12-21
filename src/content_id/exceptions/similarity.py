"""Public errors reported by the similarity fingerprint API."""

from __future__ import annotations


class FingerprintFormatError(Exception):
    """A serialized media fingerprint is malformed or has an unsupported version."""
