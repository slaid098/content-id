"""SQLite fingerprint registry public API."""

from __future__ import annotations

from content_id.registry.service import add_fingerprint as add_fingerprint
from content_id.registry.service import match_fingerprint as match_fingerprint
from content_id.registry.service import remove_fingerprint as remove_fingerprint
from content_id.registry.service import validate_database as validate_database

__all__ = [
    "add_fingerprint",
    "match_fingerprint",
    "remove_fingerprint",
    "validate_database",
]
