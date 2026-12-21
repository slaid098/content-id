"""Video similarity engine public API."""

from __future__ import annotations

from content_id.similarity.backend import resolve_ffmpeg as resolve_ffmpeg
from content_id.similarity.service import SimilarityScores as SimilarityScores
from content_id.similarity.service import compare_video_files as compare_video_files
from content_id.similarity.service import compare_video_scores as compare_video_scores

__all__ = [
    "SimilarityScores",
    "compare_video_files",
    "compare_video_scores",
    "resolve_ffmpeg",
]
