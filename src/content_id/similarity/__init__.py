"""Video similarity engine public API."""

from __future__ import annotations

from content_id.similarity.backend import resolve_ffmpeg as resolve_ffmpeg
from content_id.similarity.fingerprint import compare_fingerprints as compare_fingerprints
from content_id.similarity.fingerprint import decode_fingerprint as decode_fingerprint
from content_id.similarity.fingerprint import encode_fingerprint as encode_fingerprint
from content_id.similarity.fingerprint import extract_fingerprint as extract_fingerprint
from content_id.similarity.service import compare_video_files as compare_video_files
from content_id.similarity.service import compare_video_scores as compare_video_scores

__all__ = [
    "compare_fingerprints",
    "compare_video_files",
    "compare_video_scores",
    "decode_fingerprint",
    "encode_fingerprint",
    "extract_fingerprint",
    "resolve_ffmpeg",
]
