"""Pure feature extraction and similarity scoring for video and audio."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from content_id.constants import media

_FloatArray = NDArray[np.float64]
_BoolArray = NDArray[np.bool_]
_Uint8Array = NDArray[np.uint8]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]
_TemporalScales = tuple[float, ...]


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


def _video_frame_weights(
    first: _VideoFeatures, second: _VideoFeatures
) -> tuple[_FloatArray, _BoolArray, _BoolArray]:
    """Return color similarity and flat-frame flags for every frame pair."""
    _, colors_a, contrast_a = first
    _, colors_b, contrast_b = second
    difference = np.max(np.abs(colors_a[:, None, :] - colors_b[None, :, :]), axis=2) / 255.0
    color_similarity = np.clip(1.0 - difference, 0.0, 1.0) ** 2
    flat_a = contrast_a <= media.FLAT_CONTRAST_THRESHOLD
    flat_b = contrast_b <= media.FLAT_CONTRAST_THRESHOLD
    return color_similarity, flat_a, flat_b


def _frame_similarity_matrix(
    patterns_a: _FloatArray,
    patterns_b: _FloatArray,
    color_similarity: _FloatArray,
    flat_a: _BoolArray,
    flat_b: _BoolArray,
) -> _FloatArray:
    """Combine pattern cosine, color similarity and flat-frame rules."""
    cosine = np.clip(patterns_a @ patterns_b.T, 0.0, 1.0)
    both_flat = flat_a[:, None] & flat_b[None, :]
    either_flat = (flat_a[:, None] | flat_b[None, :]) & ~both_flat
    pattern_similarity = np.where(both_flat, 1.0, np.where(either_flat, 0.0, cosine))
    return np.clip(pattern_similarity * color_similarity, 0.0, 1.0)


def _aligned_matrix_score(
    matrix: _FloatArray,
    *,
    max_shift: int | None,
    scales: _TemporalScales,
    min_overlap_ratio: float,
) -> float:
    """Return the best mean score over time shifts and speed scales."""
    first_count, second_count = matrix.shape
    min_overlap = max(1, math.ceil(min(first_count, second_count) * min_overlap_ratio))
    first_indices = np.arange(first_count)
    best = 0.0
    for scale in scales:
        scaled = np.rint(first_indices * scale).astype(int)
        if max_shift is None:
            offsets = range(-int(scaled.max()), second_count)
        else:
            offsets = range(-max_shift, max_shift + 1)
        for offset in offsets:
            second_indices = scaled + offset
            valid = (second_indices >= 0) & (second_indices < second_count)
            if int(valid.sum()) < min_overlap:
                continue
            score = float(matrix[first_indices[valid], second_indices[valid]].mean())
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
) -> float:
    """Compute the best average cosine similarity over time shifts and scales.

    Args:
        first: Normalized feature rows of the first sequence.
        second: Normalized feature rows of the second sequence.
        max_shift: Maximum shift in steps, in both directions; ``None`` searches
            all shifts that satisfy the overlap threshold.
        min_overlap_ratio: Minimum shared length relative to the shorter input.
        scales: Temporal resampling factors for speed-changed candidates.

    Returns:
        Finite similarity in ``0..1``; zero when no valid overlap exists.
    """
    if first.shape[0] == 0 or second.shape[0] == 0:
        return 0.0
    matrix = np.clip(first @ second.T, 0.0, 1.0)
    return _aligned_matrix_score(
        matrix,
        max_shift=max_shift,
        scales=scales,
        min_overlap_ratio=min_overlap_ratio,
    )


def aligned_video_similarity(
    first: _VideoFeatures,
    second: _VideoFeatures,
    *,
    max_shift: int | None,
    min_overlap_ratio: float = media.MIN_OVERLAP_RATIO,
    scales: _TemporalScales = (1.0,),
) -> float:
    """Compute the best average video similarity across transforms and shifts.

    Args:
        first: Video features of the first sequence from :func:`video_features`.
        second: Video features of the second sequence.
        max_shift: Maximum shift in frames, in both directions; ``None`` searches
            all shifts that satisfy the overlap threshold.
        min_overlap_ratio: Minimum shared length relative to the shorter input.
        scales: Temporal resampling factors for speed-changed candidates.

    Returns:
        Finite similarity in ``0..1``; zero when no valid overlap exists.
    """
    patterns_a = first[0]
    patterns_b = second[0]
    if patterns_a.shape[0] == 0 or patterns_b.shape[0] == 0:
        return 0.0
    color_similarity, flat_a, flat_b = _video_frame_weights(first, second)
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
    for patterns_first, patterns_second, weight in candidates:
        matrix = _frame_similarity_matrix(
            patterns_first, patterns_second, color_similarity, flat_a, flat_b
        )
        score = _aligned_matrix_score(
            matrix,
            max_shift=max_shift,
            scales=scales,
            min_overlap_ratio=min_overlap_ratio,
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
    return _clamp_score(media.VIDEO_WEIGHT * video + media.AUDIO_WEIGHT * audio)
