"""Unit tests for registry coarse signatures and indexed buckets."""

from __future__ import annotations

import numpy as np

from content_id.registry.signature import build_signature
from content_id.schemas.content_id.fingerprint import MediaFingerprint


def _fingerprint(
    *,
    patterns: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    audio: np.ndarray | None = None,
) -> MediaFingerprint:
    if patterns is None:
        patterns = np.eye(8, dtype=np.float64)
    if colors is None:
        colors = np.array([[120.0, 130.0, 140.0]] * patterns.shape[0])
    contrast = np.full(patterns.shape[0], 30.0)
    return MediaFingerprint(
        format_version=1,
        sha256="a" * 64,
        patterns=patterns,
        colors=colors,
        contrast=contrast,
        audio=audio,
    )


def test_signature_is_deterministic_and_compact() -> None:
    fingerprint = _fingerprint(
        audio=np.full((4, 64), 1.0 / 8.0, dtype=np.float64),
    )

    first_values, first_buckets = build_signature(fingerprint)
    second_values, second_buckets = build_signature(fingerprint)

    assert first_values == second_values
    assert first_buckets == second_buckets
    assert len(first_values) == 30
    assert len(first_buckets) == len(set(first_buckets))
    assert first_buckets == tuple(sorted(first_buckets))


def test_signature_is_invariant_to_horizontal_flip() -> None:
    frames = np.zeros((4, 32, 32), dtype=np.float64)
    frames[0, :, :8] = 1.0
    frames[1, 8:16, :] = 1.0
    frames[2, :16, 16:] = 0.5
    frames[3, 16:, :8] = 0.75
    original = _fingerprint(patterns=frames.reshape(4, 1024))
    flipped = _fingerprint(patterns=frames[:, :, ::-1].reshape(4, 1024))

    original_values, original_buckets = build_signature(original)
    flipped_values, flipped_buckets = build_signature(flipped)

    assert original_buckets == flipped_buckets
    assert original_values == flipped_values


def test_signature_handles_missing_empty_and_short_audio() -> None:
    no_audio_values, no_audio_buckets = build_signature(_fingerprint())
    empty_audio_values, empty_audio_buckets = build_signature(
        _fingerprint(audio=np.zeros((0, 64), dtype=np.float64))
    )
    short_audio_values, short_audio_buckets = build_signature(
        _fingerprint(audio=np.ones((2, 2), dtype=np.float64))
    )

    assert no_audio_values[-8:] == b"\x00" * 8
    assert empty_audio_buckets == no_audio_buckets
    assert not [bucket for bucket in short_audio_buckets if 3_000_000 <= bucket < 5_000_000]
    assert short_audio_values[-8:] == b"\x00" * 8
    assert 0 <= max(short_audio_values) <= 255


def test_signature_handles_non_square_and_irregular_pattern_dimensions() -> None:
    irregular = _fingerprint(
        patterns=np.arange(12, dtype=np.float64).reshape(3, 4),
        colors=np.zeros((0, 3), dtype=np.float64),
    )
    fallback = _fingerprint(
        patterns=np.arange(40, dtype=np.float64).reshape(2, 20),
        colors=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )

    irregular_values, irregular_buckets = build_signature(irregular)
    fallback_values, fallback_buckets = build_signature(fallback)

    assert len(irregular_values) == 30
    assert irregular_buckets
    assert len(fallback_values) == 30
    assert fallback_buckets


def test_signature_buckets_separate_audio_groups() -> None:
    low = np.zeros((4, 64), dtype=np.float64)
    low[:, :8] = 1.0
    high = np.zeros((4, 64), dtype=np.float64)
    high[:, 40:48] = 1.0

    low_buckets = set(build_signature(_fingerprint(audio=low))[1])
    high_buckets = set(build_signature(_fingerprint(audio=high))[1])

    audio_low = {bucket for bucket in low_buckets if 3_000_000 <= bucket < 5_000_000}
    audio_high = {bucket for bucket in high_buckets if 3_000_000 <= bucket < 5_000_000}
    assert audio_low
    assert audio_high
    assert audio_low != audio_high
