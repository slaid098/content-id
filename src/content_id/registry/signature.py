"""Compact coarse signatures and indexed buckets for registry prefiltering."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from content_id.schemas.content_id.fingerprint import MediaFingerprint

_FloatArray = NDArray[np.float64]
_MEAN_BASE = 1_000_000
_STD_BASE = 2_000_000
_AUDIO_BASE = 3_000_000
_PATTERN_BASE = 5_000_000
_COLOR_BIN = 32.0
_COLOR_LEVELS = 8
_COLOR_OFFSETS = (0.0, 16.0)
_AUDIO_GROUP = 8
_PATTERN_GRID = 4


def _byte_value(value: float) -> int:
    """Clamp a real value to the inclusive byte range."""
    return int(round(min(255.0, max(0.0, value))))


def _mean_or_zero(colors: _FloatArray, *, use_std: bool) -> _FloatArray:
    """Return per-channel mean or standard deviation of frame colors."""
    if colors.shape[0] == 0:
        return np.zeros(3, dtype=np.float64)
    return colors.std(axis=0) if use_std else colors.mean(axis=0)


def _color_buckets(base: int, vector: _FloatArray) -> list[int]:
    """Return multi-probe indexed buckets tolerant to small value shifts."""
    buckets: list[int] = []
    for mask in range(1 << 3):
        code = mask
        for channel in range(3):
            offset = _COLOR_OFFSETS[(mask >> channel) & 1]
            level = int(math.floor((float(vector[channel]) + offset) / _COLOR_BIN))
            code = code * _COLOR_LEVELS + max(0, min(_COLOR_LEVELS - 1, level))
        buckets.append(base + code)
    return buckets


def _pattern_grid(patterns: _FloatArray) -> _FloatArray:
    """Pool the time-averaged spatial pattern onto a small square grid."""
    side = int(round(math.sqrt(patterns.shape[1])))
    if patterns.shape[0] == 0 or patterns.shape[1] == 0:
        return np.zeros((_PATTERN_GRID, _PATTERN_GRID), dtype=np.float64)
    if side * side != patterns.shape[1]:
        flat = patterns.mean(axis=0)
        grid = np.zeros(_PATTERN_GRID * _PATTERN_GRID, dtype=np.float64)
        grid[: min(grid.size, flat.size)] = flat[: grid.size]
        return grid.reshape(_PATTERN_GRID, _PATTERN_GRID)
    averaged = patterns.reshape(patterns.shape[0], side, side).mean(axis=0)
    if side >= _PATTERN_GRID and side % _PATTERN_GRID == 0:
        factor = side // _PATTERN_GRID
        return averaged.reshape(_PATTERN_GRID, factor, _PATTERN_GRID, factor).mean(axis=(1, 3))
    indices = np.linspace(0, side - 1, _PATTERN_GRID).round().astype(int)
    sampled: _FloatArray = averaged[np.ix_(indices, indices)]
    return sampled


def _canonical_pattern(patterns: _FloatArray) -> _FloatArray:
    """Make the coarse pattern grid invariant to horizontal mirroring."""
    grid = _pattern_grid(patterns)
    mirrored = grid[:, ::-1]
    if tuple(float(value) for value in mirrored.ravel()) < tuple(
        float(value) for value in grid.ravel()
    ):
        return mirrored
    return grid


def _pattern_bucket(grid: _FloatArray) -> int:
    """Encode a coarse 2x2 pattern grid into one bucket identifier."""
    blocks = grid.reshape(2, 2, 2, 2).mean(axis=(1, 3)).ravel()
    code = 0
    for value in blocks:
        level = min(3, max(0, int(math.floor((float(value) + 1.0) * 2.0))))
        code = code * 4 + level
    return _PATTERN_BASE + code


def _audio_signature(
    audio: _FloatArray | None,
) -> tuple[list[int], list[int]]:
    """Return coarse rerank levels and dominant-group buckets for audio."""
    if audio is None or audio.shape[0] == 0 or audio.shape[1] == 0:
        return [0] * 8, []
    mean_energy = audio.mean(axis=0)
    band_count = int(mean_energy.shape[0])
    buckets: list[int] = []
    for offset_index, offset in enumerate((0, _AUDIO_GROUP // 2)):
        group_count = (band_count - offset) // _AUDIO_GROUP
        if group_count <= 0:
            continue
        scores = [
            float(
                mean_energy[
                    offset + group * _AUDIO_GROUP : offset + (group + 1) * _AUDIO_GROUP
                ].sum()
            )
            for group in range(group_count)
        ]
        best = max(range(group_count), key=lambda index: (scores[index], -index))
        buckets.append(_AUDIO_BASE + offset_index * 32 + best)
    scores = [
        float(mean_energy[group * _AUDIO_GROUP : (group + 1) * _AUDIO_GROUP].sum())
        for group in range(min(8, band_count // _AUDIO_GROUP))
    ]
    scores.extend([0.0] * (8 - len(scores)))
    peak = max(scores)
    levels = [_byte_value(score / peak * 255.0) if peak > 0.0 else 0 for score in scores]
    return levels, buckets


def build_signature(fingerprint: MediaFingerprint) -> tuple[bytes, tuple[int, ...]]:
    """Build compact rerank bytes and indexed coarse buckets for a fingerprint.

    Args:
        fingerprint: Extracted media features.

    Returns:
        Fixed-size coarse signature bytes and bucket identifiers for SQLite.
    """
    mean_color = _mean_or_zero(fingerprint.colors, use_std=False)
    std_color = _mean_or_zero(fingerprint.colors, use_std=True)
    pattern = _canonical_pattern(fingerprint.patterns)
    audio_levels, audio_buckets = _audio_signature(fingerprint.audio)
    values = [_byte_value(value) for value in mean_color]
    values.extend(_byte_value(value) for value in std_color)
    values.extend(_byte_value((float(value) + 1.0) * 127.5) for value in pattern.ravel())
    values.extend(audio_levels)
    buckets = [
        *_color_buckets(_MEAN_BASE, mean_color),
        *_color_buckets(_STD_BASE, std_color),
        *audio_buckets,
        _pattern_bucket(pattern),
    ]
    return bytes(values), tuple(sorted(set(buckets)))
