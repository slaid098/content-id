"""Argument and path validation helpers for the content-id CLI."""

from __future__ import annotations

import os
from pathlib import Path


def validate_path(label: str, raw_path: str) -> str | None:
    """Return an error message when a path is missing, not a file or unreadable."""
    path = Path(raw_path)
    if not path.exists():
        return f"{label} path does not exist: {raw_path}"
    if not path.is_file():
        return f"{label} path is not a file: {raw_path}"
    if not os.access(path, os.R_OK):
        return f"{label} path is not readable: {raw_path}"
    return None


def validate_database_parent(raw_path: str) -> str | None:
    """Return an error message when a new database cannot live at the path."""
    path = Path(raw_path)
    if path.exists() and not path.is_file():
        return f"database path is not a file: {raw_path}"
    parent = path.parent
    if not parent.exists():
        return f"database parent directory does not exist: {raw_path}"
    if not parent.is_dir():
        return f"database parent is not a directory: {raw_path}"
    return None


def validate_id(raw_id: str) -> str | None:
    """Return an error message when an identifier is empty or whitespace."""
    if not raw_id.strip():
        return "id must not be empty"
    return None


def parse_top(raw_top: str) -> tuple[int | None, str | None]:
    """Parse a positive integer match limit and return its error if invalid."""
    try:
        value = int(raw_top)
    except ValueError:
        return None, f"--top must be a positive integer: {raw_top}"
    if value <= 0:
        return None, f"--top must be a positive integer: {raw_top}"
    return value, None
