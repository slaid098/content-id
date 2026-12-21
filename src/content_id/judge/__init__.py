"""Structured Content ID verdict engine public API."""

from __future__ import annotations

from content_id.judge.service import evaluate_verdict as evaluate_verdict
from content_id.judge.service import judge_video_files as judge_video_files
from content_id.judge.service import unavailable_verdict as unavailable_verdict

__all__ = ["evaluate_verdict", "judge_video_files", "unavailable_verdict"]
