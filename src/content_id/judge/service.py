"""Orchestration and threshold logic for the structured judge verdict."""

from __future__ import annotations

import math
from pathlib import Path

from content_id.constants.cli import FFMPEG_UNAVAILABLE_REASON
from content_id.constants.judge import (
    AUDIO_FINGERPRINT_MATCH_CODE,
    AUDIO_MATCH_THRESHOLD,
    FAILURE_MESSAGES,
    JUDGE_SCHEMA_VERSION,
    JUDGE_VERSION,
    VIDEO_FINGERPRINT_MATCH_CODE,
    VIDEO_MATCH_THRESHOLD,
)
from content_id.schemas.content_id.similarity import SimilarityScores
from content_id.schemas.content_id.verdict import JudgeFailure, JudgeResponse
from content_id.similarity import compare_video_scores


def _matches(score: float, threshold: float) -> bool:
    """Return whether a finite score reaches the match threshold."""
    if not math.isfinite(score):
        return False
    return score >= threshold


def _failure(code: str) -> JudgeFailure:
    """Build a failure entry from the fixed code and message tables."""
    return {"code": code, "message": FAILURE_MESSAGES[code]}


def evaluate_verdict(scores: SimilarityScores) -> JudgeResponse:
    """Evaluate separate similarity scores into a structured verdict.

    Args:
        scores: Video score and optional audio score in ``0..1``.

    Returns:
        Verdict with failure codes ordered video first, then audio.
    """
    failures: list[JudgeFailure] = []
    if _matches(scores.video, VIDEO_MATCH_THRESHOLD):
        failures.append(_failure(VIDEO_FINGERPRINT_MATCH_CODE))
    if scores.audio is not None and _matches(scores.audio, AUDIO_MATCH_THRESHOLD):
        failures.append(_failure(AUDIO_FINGERPRINT_MATCH_CODE))
    return {
        "schema_version": JUDGE_SCHEMA_VERSION,
        "judge_version": JUDGE_VERSION,
        "available": True,
        "checked": True,
        "passed": not failures,
        "failures": failures,
        "reason": None,
    }


def judge_video_files(original: Path, candidate: Path, *, ffmpeg_executable: str) -> JudgeResponse:
    """Compare two media files and return their structured verdict.

    Args:
        original: Path to the original video.
        candidate: Path to the candidate video.
        ffmpeg_executable: Path to an executable FFmpeg binary.

    Returns:
        Verdict based on separate video and audio similarity scores.

    Raises:
        MediaAnalysisError: Either file cannot be decoded as video or audio.
    """
    scores = compare_video_scores(
        original,
        candidate,
        ffmpeg_executable=ffmpeg_executable,
    )
    return evaluate_verdict(scores)


def unavailable_verdict() -> JudgeResponse:
    """Return the honest verdict when the media backend is unavailable.

    Returns:
        Verdict with ``passed`` set to ``None`` and the unavailable reason.
    """
    return {
        "schema_version": JUDGE_SCHEMA_VERSION,
        "judge_version": JUDGE_VERSION,
        "available": False,
        "checked": False,
        "passed": None,
        "failures": [],
        "reason": FFMPEG_UNAVAILABLE_REASON,
    }
