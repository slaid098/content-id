"""Video similarity engine public API."""

from __future__ import annotations

from content_id.similarity.backend import resolve_ffmpeg as resolve_ffmpeg
from content_id.similarity.service import compare_video_files as compare_video_files

__all__ = ["compare_video_files", "resolve_ffmpeg"]
