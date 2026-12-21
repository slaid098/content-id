"""Pure feature extraction and similarity scoring for video and audio."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from content_id.constants import media
from content_id.similarity.alignment import (
    _clamp_score,
    _normalize_rows,
)
from content_id.similarity.alignment import aligned_similarity as aligned_similarity
from content_id.similarity.alignment import (
    aligned_video_similarity as aligned_video_similarity,
)

_FloatArray = NDArray[np.float64]
_Uint8Array = NDArray[np.uint8]
_VideoFeatures = tuple[_FloatArray, _FloatArray, _FloatArray]

_VIDEO_FEATURE_CHUNK_FRAMES = 256
_AUDIO_FEATURE_CHUNK_WINDOWS = 256


def video_features(frames: _Uint8Array) -> _VideoFeatures:
    """Extract spatial patterns, mean RGB colors and contrast per frame.

    Args:
        frames: Array with shape ``(count, height, width, 3)`` in RGB order.

    Returns:
        Tuple of normalized centered grayscale patterns, mean RGB values in
        ``0..255`` and per-frame contrast RMS.
    """
    count = frames.shape[0]
    pixel_count = frames.shape[1] * frames.shape[2]
    patterns = np.zeros((count, pixel_count), dtype=np.float64)
    colors = np.zeros((count, 3), dtype=np.float64)
    contrast = np.zeros((count,), dtype=np.float64)
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    for start in range(0, count, _VIDEO_FEATURE_CHUNK_FRAMES):
        end = min(count, start + _VIDEO_FEATURE_CHUNK_FRAMES)
        rgb = frames[start:end].astype(np.float64)
        colors[start:end] = rgb.reshape(end - start, -1, 3).mean(axis=1)
        gray = (rgb @ weights).reshape(end - start, pixel_count)
        centered = gray - gray.mean(axis=1, keepdims=True)
        contrast[start:end] = np.linalg.norm(centered, axis=1) / math.sqrt(pixel_count)
        patterns[start:end] = _normalize_rows(centered)
    return patterns, colors, contrast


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
    features = np.empty((segments.shape[0], band_count), dtype=np.float64)
    window = np.hanning(window_samples)
    usable_bins = band_count * band_width
    for start in range(0, segments.shape[0], _AUDIO_FEATURE_CHUNK_WINDOWS):
        end = min(segments.shape[0], start + _AUDIO_FEATURE_CHUNK_WINDOWS)
        block = segments[start:end] * window
        spectrum = np.abs(np.fft.rfft(block, axis=1))
        bands = spectrum[:, 1 : 1 + usable_bins].reshape(end - start, band_count, band_width)
        features[start:end] = np.sqrt(bands.mean(axis=2))
    return _normalize_rows(features)


def combine_similarity(video_score: float, audio_score: float | None) -> float:
    """Combine video and optional audio similarity into a finite value in ``0..1``."""
    video = _clamp_score(video_score)
    if audio_score is None:
        return video
    audio = _clamp_score(audio_score)
    return _clamp_score(media.VIDEO_WEIGHT * video + media.AUDIO_WEIGHT * audio)
