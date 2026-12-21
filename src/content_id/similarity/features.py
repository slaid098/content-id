"""Pure feature extraction and similarity scoring for video and audio."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from functools import partial

import numpy as np
from numpy.typing import NDArray

from content_id.constants import media
from content_id.exceptions.cli import MediaAnalysisError

_FloatArray = NDArray[np.float64]
_Uint8Array = NDArray[np.uint8]
_IndexArray = NDArray[np.intp]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]
_TemporalScales = tuple[float, ...]
_OverlapScorer = Callable[[_IndexArray, _IndexArray], float]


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


def _pool_patterns(patterns: _FloatArray, side: int) -> tuple[_FloatArray, int]:
    """Area-pool square patterns to the comparison grid and renormalize."""
    grid = side
    if side > media.VIDEO_COMPARE_GRID and side % media.VIDEO_COMPARE_GRID == 0:
        grid = media.VIDEO_COMPARE_GRID
    if grid != side:
        factor = side // grid
        pooled = patterns.reshape(patterns.shape[0], grid, factor, grid, factor)
        patterns = pooled.mean(axis=(2, 4)).reshape(patterns.shape[0], grid * grid)
    return _normalize_rows(patterns), grid


def _zoom_patterns(
    patterns: _FloatArray, side: int, grid: int, keep: float = media.VIDEO_ZOOM_KEEP
) -> _FloatArray:
    """Crop the central frame region and resample it onto the grid."""
    count = patterns.shape[0]
    images = patterns.reshape(count, side, side)
    extent = side * keep
    start = (side - extent) / 2.0
    coords = np.clip(start + (np.arange(grid) + 0.5) * extent / grid - 0.5, 0.0, side - 1.0)
    low = np.floor(coords).astype(int)
    high = np.minimum(low + 1, side - 1)
    weight = coords - low
    rows = images[:, low, :] * (1.0 - weight)[:, None] + images[:, high, :] * weight[:, None]
    sampled = rows[:, :, low] * (1.0 - weight) + rows[:, :, high] * weight
    return _normalize_rows(sampled.reshape(count, grid * grid))


def _flip_patterns(patterns: _FloatArray, grid: int) -> _FloatArray:
    """Mirror each square frame pattern horizontally."""
    mirrored = patterns.reshape(patterns.shape[0], grid, grid)[:, :, ::-1]
    return _normalize_rows(mirrored.reshape(patterns.shape[0], grid * grid))


def _check_deadline(deadline: float | None) -> None:
    """Raise when the shared comparison deadline has expired."""
    if deadline is not None and time.monotonic() >= deadline:
        raise MediaAnalysisError("media analysis timed out")


def _aligned_stream_score(
    first_count: int,
    second_count: int,
    *,
    max_shift: int | None,
    scales: _TemporalScales,
    min_overlap_ratio: float,
    score_overlap: _OverlapScorer,
    deadline: float | None,
) -> float:
    """Return the best mean overlap score over time shifts and speed scales."""
    _check_deadline(deadline)
    if first_count == 0 or second_count == 0:
        return 0.0
    min_overlap = max(1, math.ceil(min(first_count, second_count) * min_overlap_ratio))
    first_indices = np.arange(first_count)
    best = 0.0
    for scale in scales:
        scaled = np.rint(first_indices * scale).astype(int)
        offsets = (
            range(-int(scaled.max()), second_count)
            if max_shift is None
            else range(-max_shift, max_shift + 1)
        )
        for offset in offsets:
            _check_deadline(deadline)
            second_indices = scaled + offset
            valid = (second_indices >= 0) & (second_indices < second_count)
            if int(valid.sum()) < min_overlap:
                continue
            score = score_overlap(first_indices[valid], second_indices[valid])
            if score > best:
                best = score
    return _clamp_score(best)


def aligned_similarity(
    first: _FloatArray,
    second: _FloatArray,
    *,
    max_shift: int | None,
    min_overlap_ratio: float = media.MIN_OVERLAP_RATIO,
    scales: _TemporalScales = (1.0,),
    deadline: float | None = None,
) -> float:
    """Compute best average cosine similarity over shifts and scales.

    Raises MediaAnalysisError when the deadline expires or limits are exceeded.
    """
    if first.shape[0] > media.MAX_AUDIO_WINDOWS or second.shape[0] > media.MAX_AUDIO_WINDOWS:
        raise MediaAnalysisError("media duration exceeds analysis limit")
    if first.shape[0] == 0 or second.shape[0] == 0:
        return 0.0

    def score_overlap(first_idx: _IndexArray, second_idx: _IndexArray) -> float:
        dots = np.sum(first[first_idx] * second[second_idx], axis=1)
        return float(np.mean(np.clip(dots, 0.0, 1.0)))

    return _aligned_stream_score(
        first.shape[0],
        second.shape[0],
        max_shift=max_shift,
        scales=scales,
        min_overlap_ratio=min_overlap_ratio,
        score_overlap=score_overlap,
        deadline=deadline,
    )


def _video_overlap_score(
    first: _VideoFeatures,
    second: _VideoFeatures,
    patterns_a: _FloatArray,
    patterns_b: _FloatArray,
    first_idx: _IndexArray,
    second_idx: _IndexArray,
) -> float:
    """Score aligned video frames without materializing a score matrix."""
    _, colors_a, contrast_a = first
    _, colors_b, contrast_b = second
    cosine = np.clip(np.sum(patterns_a[first_idx] * patterns_b[second_idx], axis=1), 0.0, 1.0)
    difference = np.max(np.abs(colors_a[first_idx] - colors_b[second_idx]), axis=1) / 255.0
    color_similarity = np.clip(1.0 - difference, 0.0, 1.0) ** 2
    flat_a = contrast_a[first_idx] <= media.FLAT_CONTRAST_THRESHOLD
    flat_b = contrast_b[second_idx] <= media.FLAT_CONTRAST_THRESHOLD
    pattern_similarity = np.where(flat_a & flat_b, 1.0, np.where(flat_a | flat_b, 0.0, cosine))
    return float(np.mean(np.clip(pattern_similarity * color_similarity, 0.0, 1.0)))


def aligned_video_similarity(
    first: _VideoFeatures,
    second: _VideoFeatures,
    *,
    max_shift: int | None,
    min_overlap_ratio: float = media.MIN_OVERLAP_RATIO,
    scales: _TemporalScales = (1.0,),
    deadline: float | None = None,
) -> float:
    """Compute best average video similarity across transforms and shifts.

    Raises MediaAnalysisError when the deadline expires or limits are exceeded.
    """
    patterns_a = first[0]
    patterns_b = second[0]
    if patterns_a.shape[0] > media.MAX_VIDEO_FRAMES or patterns_b.shape[0] > media.MAX_VIDEO_FRAMES:
        raise MediaAnalysisError("media duration exceeds analysis limit")
    if patterns_a.shape[0] == 0 or patterns_b.shape[0] == 0:
        return 0.0
    side = int(round(math.sqrt(patterns_a.shape[1])))
    candidates: tuple[tuple[_FloatArray, _FloatArray, float], ...]
    if side * side == patterns_a.shape[1] == patterns_b.shape[1]:
        base_a, grid = _pool_patterns(patterns_a, side)
        base_b, _ = _pool_patterns(patterns_b, side)
        zoom_a = _zoom_patterns(patterns_a, side, grid)
        zoom_b = _zoom_patterns(patterns_b, side, grid)
        flipped_base_b = _flip_patterns(base_b, grid)
        flipped_zoom_b = _flip_patterns(zoom_b, grid)
        candidates = (
            (base_a, base_b, 1.0),
            (base_a, flipped_base_b, 1.0),
            (base_a, zoom_b, media.VIDEO_ZOOM_WEIGHT),
            (base_a, flipped_zoom_b, media.VIDEO_ZOOM_WEIGHT),
            (zoom_a, base_b, media.VIDEO_ZOOM_WEIGHT),
            (zoom_a, flipped_base_b, media.VIDEO_ZOOM_WEIGHT),
        )
    else:
        candidates = ((_normalize_rows(patterns_a), _normalize_rows(patterns_b), 1.0),)
    best = 0.0
    for pattern_a, pattern_b, weight in candidates:
        score_overlap = partial(_video_overlap_score, first, second, pattern_a, pattern_b)
        score = _aligned_stream_score(
            patterns_a.shape[0],
            patterns_b.shape[0],
            max_shift=max_shift,
            scales=scales,
            min_overlap_ratio=min_overlap_ratio,
            score_overlap=score_overlap,
            deadline=deadline,
        )
        best = max(best, score * weight)
    return _clamp_score(best)


def has_audio_signal(samples: _FloatArray) -> bool:
    """Return whether audio samples contain energy above the silence floor."""
    if samples.size == 0:
        return False
    return float(np.max(np.abs(samples))) > media.AUDIO_SILENCE_PEAK


def audio_features(
    samples: _FloatArray,
    *,
    window_samples: int = media.AUDIO_WINDOW_SAMPLES,
    band_count: int = media.AUDIO_BAND_COUNT,
    band_width: int = media.AUDIO_BAND_WIDTH,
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
    """Combine video and optional audio similarity into a finite value in ``0..1``."""
    video = _clamp_score(video_score)
    if audio_score is None:
        return video
    audio = _clamp_score(audio_score)
    return _clamp_score(media.VIDEO_WEIGHT * video + media.AUDIO_WEIGHT * audio)
