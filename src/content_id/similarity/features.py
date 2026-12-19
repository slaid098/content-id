"""Pure feature extraction and similarity scoring for video and audio."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import (
    AUDIO_BAND_COUNT,
    AUDIO_BAND_WIDTH,
    AUDIO_SILENCE_PEAK,
    AUDIO_WEIGHT,
    AUDIO_WINDOW_SAMPLES,
    FLAT_CONTRAST_THRESHOLD,
    MIN_OVERLAP_RATIO,
    VIDEO_WEIGHT,
)

_FloatArray = NDArray[np.float64]
_Uint8Array = NDArray[np.uint8]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]


def _normalize_rows(matrix: _FloatArray) -> _FloatArray:
    """Return rows scaled to unit length, zeroing rows with no energy."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return matrix / safe_norms


def video_features(frames: _Uint8Array) -> _VideoFeatures:
    """Extract spatial patterns, mean RGB colors and contrast per frame.

    Args:
        frames: Array with shape ``(count, height, width, 3)`` in RGB order.

    Returns:
        Tuple of normalized centered grayscale patterns, mean RGB values in
        ``0..255`` and per-frame contrast RMS.
    """
    pixel_count = frames.shape[1] * frames.shape[2]
    if frames.shape[0] == 0:
        return (
            np.zeros((0, pixel_count), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    rgb = frames.astype(np.float64)
    colors = rgb.reshape(frames.shape[0], -1, 3).mean(axis=1)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    gray = rgb @ weights
    flat = gray.reshape(gray.shape[0], pixel_count)
    centered = flat - flat.mean(axis=1, keepdims=True)
    contrast = np.linalg.norm(centered, axis=1) / math.sqrt(pixel_count)
    return _normalize_rows(centered), colors, contrast


def _overlap_bounds(first_count: int, second_count: int, shift: int) -> tuple[int, int, int] | None:
    """Return aligned slice starts and overlap length for one shift."""
    if shift >= 0:
        if shift >= first_count:
            return None
        first_start, second_start = shift, 0
    else:
        offset = -shift
        if offset >= second_count:
            return None
        first_start, second_start = 0, offset
    overlap = min(first_count - first_start, second_count - second_start)
    if overlap <= 0:
        return None
    return first_start, second_start, overlap


def _overlap_similarity(
    first: _FloatArray, second: _FloatArray, shift: int
) -> tuple[float, int] | None:
    """Return mean clipped cosine similarity and overlap length for one shift."""
    bounds = _overlap_bounds(first.shape[0], second.shape[0], shift)
    if bounds is None:
        return None
    first_start, second_start, overlap = bounds
    dots = np.sum(
        first[first_start : first_start + overlap] * second[second_start : second_start + overlap],
        axis=1,
    )
    score = float(np.mean(np.clip(dots, 0.0, 1.0)))
    return score, overlap


def aligned_similarity(
    first: _FloatArray,
    second: _FloatArray,
    *,
    max_shift: int,
    min_overlap_ratio: float = MIN_OVERLAP_RATIO,
) -> float:
    """Compute the best average cosine similarity over allowed time shifts.

    Args:
        first: Normalized feature rows of the first sequence.
        second: Normalized feature rows of the second sequence.
        max_shift: Maximum shift in sequence steps, in both directions.
        min_overlap_ratio: Minimum shared length relative to the shorter input.

    Returns:
        Finite similarity in ``0..1``; zero when no valid overlap exists.
    """
    first_count = first.shape[0]
    second_count = second.shape[0]
    if first_count == 0 or second_count == 0:
        return 0.0
    min_overlap = max(1, math.ceil(min(first_count, second_count) * min_overlap_ratio))
    best = 0.0
    for shift in range(-max_shift, max_shift + 1):
        overlap = _overlap_similarity(first, second, shift)
        if overlap is None:
            continue
        score, length = overlap
        if length < min_overlap:
            continue
        best = max(best, score)
    return _clamp_score(best)


def _video_overlap_score(
    first: _VideoFeatures,
    second: _VideoFeatures,
    *,
    first_start: int,
    second_start: int,
    overlap: int,
) -> float:
    """Return mean frame similarity over one aligned overlap."""
    patterns_a, colors_a, contrast_a = first
    patterns_b, colors_b, contrast_b = second
    end_a = first_start + overlap
    end_b = second_start + overlap
    color_difference = (
        np.max(
            np.abs(colors_a[first_start:end_a] - colors_b[second_start:end_b]),
            axis=1,
        )
        / 255.0
    )
    color_similarity = np.clip(1.0 - color_difference, 0.0, 1.0) ** 2
    pattern_cosine = np.clip(
        np.sum(
            patterns_a[first_start:end_a] * patterns_b[second_start:end_b],
            axis=1,
        ),
        0.0,
        1.0,
    )
    flat_a = contrast_a[first_start:end_a] <= FLAT_CONTRAST_THRESHOLD
    flat_b = contrast_b[second_start:end_b] <= FLAT_CONTRAST_THRESHOLD
    pattern_similarity = np.where(
        flat_a & flat_b,
        1.0,
        np.where(flat_a | flat_b, 0.0, pattern_cosine),
    )
    return float(np.mean(np.clip(pattern_similarity * color_similarity, 0.0, 1.0)))


def aligned_video_similarity(
    first: _VideoFeatures,
    second: _VideoFeatures,
    *,
    max_shift: int,
    min_overlap_ratio: float = MIN_OVERLAP_RATIO,
) -> float:
    """Compute the best average video similarity over allowed time shifts.

    Args:
        first: Video features of the first sequence from :func:`video_features`.
        second: Video features of the second sequence.
        max_shift: Maximum shift in frames, in both directions.
        min_overlap_ratio: Minimum shared length relative to the shorter input.

    Returns:
        Finite similarity in ``0..1``; zero when no valid overlap exists.
    """
    first_count = first[0].shape[0]
    second_count = second[0].shape[0]
    if first_count == 0 or second_count == 0:
        return 0.0
    min_overlap = max(1, math.ceil(min(first_count, second_count) * min_overlap_ratio))
    best = 0.0
    for shift in range(-max_shift, max_shift + 1):
        bounds = _overlap_bounds(first_count, second_count, shift)
        if bounds is None:
            continue
        first_start, second_start, overlap = bounds
        if overlap < min_overlap:
            continue
        score = _video_overlap_score(
            first,
            second,
            first_start=first_start,
            second_start=second_start,
            overlap=overlap,
        )
        best = max(best, score)
    return _clamp_score(best)


def has_audio_signal(samples: _FloatArray) -> bool:
    """Return whether audio samples contain energy above the silence floor."""
    if samples.size == 0:
        return False
    return float(np.max(np.abs(samples))) > AUDIO_SILENCE_PEAK


def audio_features(
    samples: _FloatArray,
    *,
    window_samples: int = AUDIO_WINDOW_SAMPLES,
    band_count: int = AUDIO_BAND_COUNT,
    band_width: int = AUDIO_BAND_WIDTH,
) -> _FloatArray:
    """Convert mono PCM samples into normalized spectral band vectors.

    Args:
        samples: Mono PCM samples.
        window_samples: Number of samples in each analysis window.
        band_count: Number of pooled frequency bands per window.
        band_width: Number of FFT bins merged into one band.

    Returns:
        Array with shape ``(windows, band_count)`` and unit-length rows.
    """
    if samples.size == 0:
        return np.zeros((0, band_count), dtype=np.float64)
    padded = samples
    remainder = samples.size % window_samples
    if remainder != 0:
        padded = np.pad(samples, (0, window_samples - remainder))
    segments = padded.reshape(-1, window_samples)
    window = np.hanning(window_samples)
    spectrum = np.abs(np.fft.rfft(segments * window, axis=1))
    usable_bins = band_count * band_width
    bands = spectrum[:, 1 : 1 + usable_bins].reshape(segments.shape[0], band_count, band_width)
    features = np.sqrt(bands.mean(axis=2))
    return _normalize_rows(features)


def _clamp_score(value: float) -> float:
    """Return a finite value clamped to the unit interval."""
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


def combine_similarity(video_score: float, audio_score: float | None) -> float:
    """Combine video and optional audio similarity into one value in ``0..1``.

    Args:
        video_score: Video similarity score.
        audio_score: Audio similarity score, or ``None`` when audio is absent.

    Returns:
        Finite combined similarity clamped to ``0..1``.
    """
    video = _clamp_score(video_score)
    if audio_score is None:
        return video
    audio = _clamp_score(audio_score)
    return _clamp_score(VIDEO_WEIGHT * video + AUDIO_WEIGHT * audio)
