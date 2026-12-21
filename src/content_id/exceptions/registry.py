"""Public errors reported by the fingerprint registry."""

from __future__ import annotations


class RegistryError(Exception):
    """A registry database operation failed or the database is invalid."""
