"""Media similarity engine orchestration."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import (
    MAX_AUDIO_SAMPLES,
    MAX_VIDEO_FRAMES,
    TEMPORAL_SCALE_FACTORS,
    TOTAL_TIMEOUT_SECONDS,
)
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.backend import (
    decode_audio_samples,
    decode_video_frames,
)
from content_id.similarity.features import (
    aligned_similarity,
    aligned_video_similarity,
    audio_features,
    combine_similarity,
    has_audio_signal,
    video_features,
)


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_limit(count: int, limit: int, path: Path) -> None:
    """Raise when a decoded media sequence exceeds the analysis limit."""
    if count > limit:
        raise MediaAnalysisError(f"media duration exceeds analysis limit: {path}")


def _video_similarity(
    original_frames: NDArray[np.uint8],
    candidate_frames: NDArray[np.uint8],
    deadline: float,
) -> float:
    """Return video similarity from decoded frames within the deadline."""
    return aligned_video_similarity(
        video_features(original_frames),
        video_features(candidate_frames),
        max_shift=None,
        scales=TEMPORAL_SCALE_FACTORS,
        deadline=deadline,
    )


def _audio_similarity(
    original_samples: NDArray[np.float64] | None,
    candidate_samples: NDArray[np.float64] | None,
    deadline: float,
) -> float | None:
    """Return audio similarity when both files contain audio, otherwise ``None``."""
    if original_samples is None or candidate_samples is None:
        return None
    if not has_audio_signal(original_samples) or not has_audio_signal(candidate_samples):
        return None
    return aligned_similarity(
        audio_features(original_samples),
        audio_features(candidate_samples),
        max_shift=None,
        scales=TEMPORAL_SCALE_FACTORS,
        deadline=deadline,
    )


def compare_video_files(original: Path, candidate: Path, *, ffmpeg_executable: str) -> float:
    """Compute deterministic content similarity for two media files.

    Args:
        original: Path to the original video.
        candidate: Path to the candidate video.
        ffmpeg_executable: Path to an executable FFmpeg binary.

    Returns:
        Finite similarity score in ``0..1``; identical bytes score ``1.0``.

    Raises:
        MediaAnalysisError: Either file cannot be decoded as video or audio.
    """
    deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS
    original_frames = decode_video_frames(ffmpeg_executable, original, deadline=deadline)
    candidate_frames = decode_video_frames(ffmpeg_executable, candidate, deadline=deadline)
    _check_limit(original_frames.shape[0], MAX_VIDEO_FRAMES, original)
    _check_limit(candidate_frames.shape[0], MAX_VIDEO_FRAMES, candidate)
    original_samples = decode_audio_samples(ffmpeg_executable, original, deadline=deadline)
    candidate_samples = decode_audio_samples(ffmpeg_executable, candidate, deadline=deadline)
    for path, samples in ((original, original_samples), (candidate, candidate_samples)):
        if samples is not None:
            _check_limit(samples.size, MAX_AUDIO_SAMPLES, path)
    if _file_sha256(original) == _file_sha256(candidate):
        return 1.0
    video_score = _video_similarity(original_frames, candidate_frames, deadline)
    audio_score = _audio_similarity(original_samples, candidate_samples, deadline)
    return combine_similarity(video_score, audio_score)
