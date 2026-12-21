"""Structured Content ID verdict engine public API."""

from __future__ import annotations

from content_id.judge.service import judge_video_files as judge_video_files
from content_id.judge.service import unavailable_verdict as unavailable_verdict

__all__ = ["judge_video_files", "unavailable_verdict"]
