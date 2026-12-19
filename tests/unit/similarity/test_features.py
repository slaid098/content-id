import math

import numpy as np
import pytest

from content_id.similarity.features import (
    aligned_similarity,
    aligned_video_similarity,
    audio_features,
    combine_similarity,
    has_audio_signal,
    video_features,
)


def test_video_features_are_unit_length_and_discriminate_patterns() -> None:
    first = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    first[0, :4, :, :] = 255
    first[1, :, 4:, :] = 255
    second = np.zeros_like(first)
    second[0, :, :4, :] = 255
    second[1, 4:, :, :] = 255

    first_features = video_features(first)
    second_features = video_features(second)
    patterns, colors, contrast = first_features

    assert patterns.shape == (2, 64)
    assert colors.shape == (2, 3)
    assert contrast.shape == (2,)
    assert np.allclose(np.linalg.norm(patterns, axis=1), 1.0)
    assert aligned_video_similarity(first_features, first_features, max_shift=0) == pytest.approx(
        1.0
    )
    assert aligned_video_similarity(first_features, second_features, max_shift=0) < 0.2


def test_video_features_handle_empty_and_constant_frames() -> None:
    empty = np.zeros((0, 4, 4, 3), dtype=np.uint8)
    constant = np.full((1, 4, 4, 3), 128, dtype=np.uint8)
    black = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    white = np.full((1, 4, 4, 3), 255, dtype=np.uint8)

    empty_features = video_features(empty)
    assert empty_features[0].shape == (0, 16)
    assert empty_features[1].shape == (0, 3)
    features = video_features(constant)
    assert all(np.isfinite(part).all() for part in features)
    assert aligned_video_similarity(features, features, max_shift=2) == pytest.approx(1.0)
    assert (
        aligned_video_similarity(video_features(black), video_features(white), max_shift=0) == 0.0
    )


def test_different_flat_colors_have_low_similarity() -> None:
    red = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    red[:, :, :, 0] = 255
    blue = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    blue[:, :, :, 2] = 255
    black = np.zeros((1, 8, 8, 3), dtype=np.uint8)

    red_features = video_features(red)
    assert aligned_video_similarity(red_features, video_features(red), max_shift=0) == 1.0
    assert aligned_video_similarity(red_features, video_features(blue), max_shift=0) < 0.1
    assert aligned_video_similarity(red_features, video_features(black), max_shift=0) < 0.1


def test_aligned_video_similarity_accepts_time_shift() -> None:
    base = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    base[0, :2, :, :] = 255
    base[1, :, :2, :] = 255
    shifted = np.concatenate([np.zeros((1, 4, 4, 3), dtype=np.uint8), base])

    assert aligned_video_similarity(
        video_features(base), video_features(shifted), max_shift=1
    ) == pytest.approx(1.0)


def test_aligned_similarity_accepts_time_shift_and_penalizes_unrelated() -> None:
    base = np.eye(4, 8, dtype=np.float64)
    shifted = np.vstack([np.zeros((2, 8)), base])
    unrelated = np.hstack([np.zeros((4, 4)), np.eye(4)])

    assert aligned_similarity(base, shifted, max_shift=2) == pytest.approx(1.0)
    assert aligned_similarity(base, unrelated, max_shift=2) == 0.0


def test_aligned_similarity_handles_single_row_and_empty_inputs() -> None:
    one = np.ones((1, 4), dtype=np.float64)
    assert aligned_similarity(one, one, max_shift=5) == pytest.approx(1.0)
    empty = np.zeros((0, 4), dtype=np.float64)
    assert aligned_similarity(one, empty, max_shift=2) == 0.0
    assert aligned_similarity(empty, empty, max_shift=2) == 0.0


def test_audio_features_discriminate_frequencies_and_pad_short_signal() -> None:
    sample_rate = 8000
    time = np.arange(sample_rate, dtype=np.float64) / sample_rate
    low = np.sin(2.0 * math.pi * 440.0 * time)
    high = np.sin(2.0 * math.pi * 1000.0 * time)

    low_features = audio_features(low)
    high_features = audio_features(high)
    short_features = audio_features(low[:100])

    assert low_features.shape == (4, 64)
    assert short_features.shape == (1, 64)
    assert np.allclose(np.linalg.norm(low_features, axis=1), 1.0)
    assert aligned_similarity(low_features, low_features, max_shift=0) == pytest.approx(1.0)
    assert aligned_similarity(low_features, high_features, max_shift=0) < 0.05
    assert audio_features(np.zeros(0, dtype=np.float64)).shape == (0, 64)
    assert not has_audio_signal(np.zeros(100, dtype=np.float64))
    assert not has_audio_signal(np.zeros(0, dtype=np.float64))
    assert has_audio_signal(low)


def test_combine_similarity_clamps_and_ignores_missing_audio() -> None:
    assert combine_similarity(0.8, None) == pytest.approx(0.8)
    assert combine_similarity(0.5, 1.0) == pytest.approx(0.65)
    assert combine_similarity(float("nan"), 0.2) == pytest.approx(0.06)
    assert combine_similarity(-1.0, float("inf")) == 0.0
    assert combine_similarity(2.0, 2.0) == 1.0
