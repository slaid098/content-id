"""FFT-based candidate alignment for long media sequences."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from content_id.constants import media
from content_id.exceptions.cli import MediaAnalysisError

_FloatArray = NDArray[np.float64]
_IndexArray = NDArray[np.intp]
_TemporalScales = tuple[float, ...]
_OverlapScorer = Callable[[_IndexArray, _IndexArray], float]


def _check_deadline(deadline: float | None) -> None:
    """Raise when the shared comparison deadline has expired."""
    if deadline is not None and time.monotonic() >= deadline:
        raise MediaAnalysisError("media analysis timed out")


def _resample_rows(rows: _FloatArray, scale: float) -> _FloatArray:
    """Sample rows on a scaled index grid for correlation search."""
    if scale == 1.0:
        return rows
    limit = int(math.ceil((rows.shape[0] - 1) / scale)) + 2
    indices = np.rint(np.arange(limit, dtype=np.float64) * scale).astype(int)
    result: _FloatArray = rows[indices[indices < rows.shape[0]]]
    return result


def _correlate_rows(first: _FloatArray, second: _FloatArray, deadline: float | None) -> _FloatArray:
    """Return full cross-correlation sums across descriptor dimensions."""
    first_count, dimension = first.shape
    second_count = second.shape[0]
    size = first_count + second_count - 1
    length = 1 << (size - 1).bit_length()
    accumulator = np.zeros(length // 2 + 1, dtype=np.complex128)
    for column in range(dimension):
        _check_deadline(deadline)
        spectrum_a = np.fft.rfft(first[:, column], n=length)
        spectrum_b = np.fft.rfft(second[:, column], n=length)
        accumulator += np.conj(spectrum_a) * spectrum_b
    circular = np.fft.irfft(accumulator, n=length)
    negative = circular[length - (first_count - 1) :] if first_count > 1 else circular[:0]
    return np.concatenate((negative, circular[:second_count]))


def _candidate_lags(
    first: _FloatArray,
    second: _FloatArray,
    *,
    required_overlap: int,
    deadline: float | None,
) -> list[int]:
    """Return lag indices with the strongest mean correlation."""
    first_count = first.shape[0]
    second_count = second.shape[0]
    correlation = _correlate_rows(first, second, deadline)
    lags = np.arange(-(first_count - 1), second_count)
    starts = np.maximum(0, -lags)
    ends = np.minimum(first_count, second_count - lags)
    counts = ends - starts
    valid = counts >= required_overlap
    if not bool(valid.any()):
        return []
    valid_indices = np.flatnonzero(valid)
    scores = correlation[valid] / counts[valid]
    count = min(media.FFT_TOP_CANDIDATES, valid_indices.size)
    if valid_indices.size > count:
        top = np.argpartition(scores, -count)[-count:]
        valid_indices = valid_indices[top]
    return [int(lags[index]) for index in valid_indices]


def _fft_score(
    first_count: int,
    second_count: int,
    *,
    min_overlap: int,
    scales: _TemporalScales,
    descriptor_first: _FloatArray,
    descriptor_second: _FloatArray,
    score_overlap: _OverlapScorer,
    deadline: float | None,
) -> float:
    """Find top alignment offsets by FFT, then refine exact overlap scores."""
    _check_deadline(deadline)
    first_indices = np.arange(first_count)
    best = 0.0
    for scale in scales:
        resampled = _resample_rows(descriptor_second, scale)
        lags = _candidate_lags(
            descriptor_first,
            resampled,
            required_overlap=max(1, min_overlap - 2),
            deadline=deadline,
        )
        offsets = {int(round(scale * lag)) + delta for lag in lags for delta in (-1, 0, 1)}
        scaled = np.rint(first_indices * scale).astype(int)
        for offset in sorted(offsets):
            _check_deadline(deadline)
            second_indices = scaled + offset
            valid = (second_indices >= 0) & (second_indices < second_count)
            if int(valid.sum()) < min_overlap:
                continue
            score = score_overlap(first_indices[valid], second_indices[valid])
            if score > best:
                best = score
    return _clamp(best)


def _clamp(value: float) -> float:
    """Return a finite score clamped to the unit interval."""
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))
