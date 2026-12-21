"""Time alignment and similarity scoring for extracted media features."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from functools import partial

import numpy as np
from numpy.typing import NDArray

from content_id.constants import media
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.correlation import _fft_score

_FloatArray = NDArray[np.float64]
_IndexArray = NDArray[np.intp]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]
_TemporalScales = tuple[float, ...]
_OverlapScorer = Callable[[_IndexArray, _IndexArray], float]


def _normalize_rows(matrix: _FloatArray) -> _FloatArray:
    """Return rows scaled to unit length, zeroing rows with no energy."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return matrix / safe_norms


def _clamp_score(value: float) -> float:
    """Return a finite value clamped to the unit interval."""
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


def _check_deadline(deadline: float | None) -> None:
    """Raise when the shared comparison deadline has expired."""
    if deadline is not None and time.monotonic() >= deadline:
        raise MediaAnalysisError("media analysis timed out")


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


def _exhaustive_score(
    first_count: int,
    second_count: int,
    *,
    max_shift: int | None,
    min_overlap: int,
    scales: _TemporalScales,
    score_overlap: _OverlapScorer,
    deadline: float | None,
) -> float:
    """Return the best mean overlap score over bounded time shifts."""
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


def _aligned_candidate_score(
    first_count: int,
    second_count: int,
    *,
    max_shift: int | None,
    min_overlap_ratio: float,
    scales: _TemporalScales,
    descriptor_first: _FloatArray,
    descriptor_second: _FloatArray,
    score_overlap: _OverlapScorer,
    deadline: float | None,
) -> float:
    """Return best score for one descriptor pair across shifts and scales."""
    _check_deadline(deadline)
    if first_count == 0 or second_count == 0:
        return 0.0
    min_overlap = max(1, math.ceil(min(first_count, second_count) * min_overlap_ratio))
    exhaustive = (
        max_shift is not None or max(first_count, second_count) <= media.EXHAUSTIVE_MATCH_LIMIT
    )
    if exhaustive:
        return _exhaustive_score(
            first_count,
            second_count,
            max_shift=max_shift,
            min_overlap=min_overlap,
            scales=scales,
            score_overlap=score_overlap,
            deadline=deadline,
        )
    return _fft_score(
        first_count,
        second_count,
        min_overlap=min_overlap,
        scales=scales,
        descriptor_first=descriptor_first,
        descriptor_second=descriptor_second,
        score_overlap=score_overlap,
        deadline=deadline,
    )


def aligned_similarity(
    first: _FloatArray,
    second: _FloatArray,
    *,
    max_shift: int | None,
    min_overlap_ratio: float = media.MIN_OVERLAP_RATIO,
    scales: _TemporalScales = (1.0,),
    deadline: float | None = None,
) -> float:
    """Compute best average cosine similarity over shifts and scales."""

    def score_overlap(first_idx: _IndexArray, second_idx: _IndexArray) -> float:
        dots = np.sum(first[first_idx] * second[second_idx], axis=1)
        return float(np.mean(np.clip(dots, 0.0, 1.0)))

    return _aligned_candidate_score(
        first.shape[0],
        second.shape[0],
        max_shift=max_shift,
        min_overlap_ratio=min_overlap_ratio,
        scales=scales,
        descriptor_first=first,
        descriptor_second=second,
        score_overlap=score_overlap,
        deadline=deadline,
    )


def _video_descriptor(features: _VideoFeatures, patterns: _FloatArray) -> _FloatArray:
    """Build a pattern and color descriptor for candidate lag search."""
    colors = features[1]
    centered = colors - colors.mean(axis=0, keepdims=True)
    return np.concatenate((patterns, centered / 255.0), axis=1)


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
    """Compute best average video similarity across transforms and shifts."""
    patterns_a = first[0]
    patterns_b = second[0]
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
        descriptor_a = _video_descriptor(first, pattern_a)
        descriptor_b = _video_descriptor(second, pattern_b)
        score_overlap = partial(_video_overlap_score, first, second, pattern_a, pattern_b)
        score = _aligned_candidate_score(
            patterns_a.shape[0],
            patterns_b.shape[0],
            max_shift=max_shift,
            min_overlap_ratio=min_overlap_ratio,
            scales=scales,
            descriptor_first=descriptor_a,
            descriptor_second=descriptor_b,
            score_overlap=score_overlap,
            deadline=deadline,
        )
        best = max(best, score * weight)
    return _clamp_score(best)
