from pathlib import Path

import numpy as np
import pytest

from content_id.constants import media
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity import service


def _frames(count: int) -> np.ndarray:
    return np.zeros((count, 32, 32, 3), dtype=np.uint8)


def _samples(count: int) -> np.ndarray:
    return np.zeros(count, dtype=np.float64)


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "original.mp4", tmp_path / "candidate.mp4"


def test_compare_rejects_too_many_video_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, candidate = _paths(tmp_path)
    frames = _frames(media.MAX_VIDEO_FRAMES + 1)
    audio_calls: list[Path] = []

    monkeypatch.setattr(service, "decode_video_frames", lambda *_args, **_kwargs: frames)
    monkeypatch.setattr(
        service,
        "decode_audio_samples",
        lambda _ffmpeg, path, **_kwargs: audio_calls.append(path) or None,
    )

    with pytest.raises(MediaAnalysisError, match="limit"):
        service.compare_video_files(original, candidate, ffmpeg_executable="ffmpeg")
    assert audio_calls == []


def test_compare_rejects_too_many_audio_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, candidate = _paths(tmp_path)
    frames = _frames(1)
    samples = _samples(media.MAX_AUDIO_SAMPLES + 1)

    monkeypatch.setattr(service, "decode_video_frames", lambda *_args, **_kwargs: frames)
    monkeypatch.setattr(service, "decode_audio_samples", lambda *_args, **_kwargs: samples)

    with pytest.raises(MediaAnalysisError, match="limit"):
        service.compare_video_files(original, candidate, ffmpeg_executable="ffmpeg")
