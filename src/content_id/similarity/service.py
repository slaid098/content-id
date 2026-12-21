"""Media similarity engine orchestration."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import TEMPORAL_SCALE_FACTORS, TOTAL_TIMEOUT_SECONDS
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.features import (
    aligned_similarity,
    aligned_video_similarity,
    audio_features,
    combine_similarity,
    has_audio_signal,
    video_features,
)
from content_id.similarity.streaming import stream_audio_samples, stream_video_frames

_FloatArray = NDArray[np.float64]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]


def _file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_video_features(executable: str, path: Path, deadline: float) -> _VideoFeatures:
    """Stream decoded frames and return their extracted video features."""
    chunks = [
        video_features(chunk) for chunk in stream_video_frames(executable, path, deadline=deadline)
    ]
    if not chunks:
        raise MediaAnalysisError(f"cannot decode video file: {path}")
    patterns = np.concatenate([chunk[0] for chunk in chunks], axis=0)
    colors = np.concatenate([chunk[1] for chunk in chunks], axis=0)
    contrast = np.concatenate([chunk[2] for chunk in chunks], axis=0)
    return patterns, colors, contrast


def _decode_audio_features(executable: str, path: Path, deadline: float) -> _FloatArray | None:
    """Stream decoded audio and return features when a signal is present."""
    parts: list[_FloatArray] = []
    has_signal = False
    for samples in stream_audio_samples(executable, path, deadline=deadline):
        if has_audio_signal(samples):
            has_signal = True
        parts.append(audio_features(samples))
    if not parts or not has_signal:
        return None
    return np.concatenate(parts, axis=0)


def _video_similarity(
    original_features: _VideoFeatures,
    candidate_features: _VideoFeatures,
    deadline: float,
) -> float:
    """Return video similarity from extracted features within the deadline."""
    return aligned_video_similarity(
        original_features,
        candidate_features,
        max_shift=None,
        scales=TEMPORAL_SCALE_FACTORS,
        deadline=deadline,
    )


def _audio_similarity(
    original_features: _FloatArray | None,
    candidate_features: _FloatArray | None,
    deadline: float,
) -> float | None:
    """Return audio similarity when both files contain audio, otherwise ``None``."""
    if original_features is None or candidate_features is None:
        return None
    return aligned_similarity(
        original_features,
        candidate_features,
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
    original_video = _decode_video_features(ffmpeg_executable, original, deadline)
    candidate_video = _decode_video_features(ffmpeg_executable, candidate, deadline)
    original_audio = _decode_audio_features(ffmpeg_executable, original, deadline)
    candidate_audio = _decode_audio_features(ffmpeg_executable, candidate, deadline)
    if _file_sha256(original) == _file_sha256(candidate):
        return 1.0
    video_score = _video_similarity(original_video, candidate_video, deadline)
    audio_score = _audio_similarity(original_audio, candidate_audio, deadline)
    return combine_similarity(video_score, audio_score)
