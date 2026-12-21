import time

import numpy as np
import pytest

from content_id.constants import media
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.features import (
    aligned_similarity,
    aligned_video_similarity,
    video_features,
)


def test_aligned_similarity_searches_unbounded_shifts_and_speed_scales() -> None:
    base = np.eye(20, dtype=np.float64)
    shifted = np.vstack([np.zeros((6, 20), dtype=np.float64), base])
    scaled = np.zeros((21, 20), dtype=np.float64)
    for index in range(20):
        scaled[int(round(index * 1.05))] = base[index]

    assert aligned_similarity(base, shifted, max_shift=None) == pytest.approx(1.0)
    assert aligned_similarity(base, shifted, max_shift=2) < 0.5
    assert aligned_similarity(base, scaled, max_shift=None, scales=(1.05,)) == pytest.approx(1.0)


def test_aligned_similarity_respects_min_overlap_ratio() -> None:
    base = np.eye(10, dtype=np.float64)
    second = np.zeros((5, 10), dtype=np.float64)
    second[3:5] = base[0:2]

    strict = aligned_similarity(base, second, max_shift=None)
    relaxed = aligned_similarity(base, second, max_shift=None, min_overlap_ratio=0.4)

    assert strict < 0.8
    assert relaxed == pytest.approx(1.0)


def test_aligned_video_similarity_handles_mirror_crop_and_non_square_frames() -> None:
    rows, columns = np.mgrid[0:32, 0:32]
    frames = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    for index in range(3):
        frames[index, :, :, 0] = (columns * 6 + index * 20) % 255
        frames[index, :, :, 1] = (rows * 7) % 255
        frames[index, :, :, 2] = ((rows + columns) * 3 + index * 10) % 255
    features = video_features(frames)
    flipped = video_features(frames[:, :, ::-1, :])
    cropped = frames[:, 2:30, 2:30, :]
    indices = np.linspace(0, 27, 32).round().astype(int)
    zoomed = cropped[:, indices, :, :][:, :, indices, :]

    assert aligned_video_similarity(features, flipped, max_shift=None) == pytest.approx(1.0)
    assert aligned_video_similarity(features, video_features(zoomed), max_shift=None) >= 0.7

    rectangular = np.zeros((2, 4, 6, 3), dtype=np.uint8)
    rectangular[0, :2, :, :] = 200
    rectangular_features = video_features(rectangular)
    assert aligned_video_similarity(rectangular_features, rectangular_features, max_shift=0) == (
        pytest.approx(1.0)
    )


def test_aligned_video_similarity_handles_empty_features() -> None:
    empty = video_features(np.zeros((0, 4, 4, 3), dtype=np.uint8))
    constant = video_features(np.full((1, 4, 4, 3), 128, dtype=np.uint8))

    assert aligned_video_similarity(empty, constant, max_shift=None) == 0.0
    assert aligned_video_similarity(constant, empty, max_shift=None) == 0.0


def test_aligned_similarity_checks_deadline_and_handles_long_sequences() -> None:
    count = media.EXHAUSTIVE_MATCH_LIMIT + 32
    generator = np.random.default_rng(7)
    base = generator.random((count, 8))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    shifted = np.vstack([np.zeros((5, 8), dtype=np.float64), base])
    scaled = np.zeros((int(round((count - 1) * 1.05)) + 1, 8), dtype=np.float64)
    for index in range(count):
        scaled[int(round(index * 1.05))] = base[index]

    with pytest.raises(MediaAnalysisError, match="timed out"):
        aligned_similarity(base, base, max_shift=None, deadline=time.monotonic() - 1.0)
    assert aligned_similarity(base, shifted, max_shift=None) == pytest.approx(1.0)
    assert aligned_similarity(base, scaled, max_shift=None, scales=(1.05,)) == pytest.approx(1.0)


def test_aligned_video_similarity_checks_deadline_and_handles_long_sequences() -> None:
    count = media.EXHAUSTIVE_MATCH_LIMIT + 4
    row_grid, column_grid = np.mgrid[0:4, 0:4]
    rows = row_grid[None, :, :]
    columns = column_grid[None, :, :]
    indices = np.arange(count)[:, None, None]
    value = (columns * 37 + rows * 53 + indices * 29) % 255
    frames = np.stack((value, (value * 3) % 255, (value * 7) % 255), axis=-1).astype(np.uint8)
    features = video_features(frames)
    shifted_frames = np.concatenate([np.zeros((3, 4, 4, 3), dtype=np.uint8), frames], axis=0)
    shifted = video_features(shifted_frames)

    with pytest.raises(MediaAnalysisError, match="timed out"):
        aligned_video_similarity(
            features,
            features,
            max_shift=None,
            deadline=time.monotonic() - 1.0,
        )
    assert aligned_video_similarity(features, shifted, max_shift=None) == pytest.approx(1.0)
