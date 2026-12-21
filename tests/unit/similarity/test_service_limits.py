from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from content_id.similarity import service
from content_id.similarity.streaming import _FfmpegStreamError


def _video_chunks(count: int) -> list[np.ndarray]:
    frames = np.zeros((count, 32, 32, 3), dtype=np.uint8)
    return [frames[start : start + 100] for start in range(0, count, 100)]


def _audio_chunks(count: int) -> list[np.ndarray]:
    samples = np.zeros(count, dtype=np.float64)
    return [samples[start : start + 200_000] for start in range(0, count, 200_000)]


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "original.mp4", tmp_path / "candidate.mp4"


def test_compare_accepts_sequences_beyond_old_limits_and_identical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, candidate = _paths(tmp_path)
    content = b"identical-media-bytes"
    original.write_bytes(content)
    candidate.write_bytes(content)
    videos = _video_chunks(300)
    audios = _audio_chunks(1_000_000)

    def fake_video(_executable: str, _path: Path, *, deadline: float) -> Iterator[np.ndarray]:
        assert deadline > 0.0
        return iter(videos)

    def fake_audio(_executable: str, _path: Path, *, deadline: float) -> Iterator[np.ndarray]:
        assert deadline > 0.0
        return iter(audios)

    monkeypatch.setattr(service, "stream_video_frames", fake_video)
    monkeypatch.setattr(service, "stream_audio_samples", fake_audio)

    assert service.compare_video_files(original, candidate, ffmpeg_executable="ffmpeg") == 1.0


def test_compare_streams_features_for_different_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, candidate = _paths(tmp_path)
    original.write_bytes(b"first")
    candidate.write_bytes(b"second")
    frames = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    frames[:, :16, :, :] = 255

    def fake_video(_executable: str, path: Path, *, deadline: float) -> Iterator[np.ndarray]:
        assert deadline > 0.0
        if path == original:
            return iter([frames])
        return iter([frames[:, :, ::-1, :]])

    def fake_audio(_executable: str, _path: Path, *, deadline: float) -> Iterator[np.ndarray]:
        assert deadline > 0.0
        return iter([])

    monkeypatch.setattr(service, "stream_video_frames", fake_video)
    monkeypatch.setattr(service, "stream_audio_samples", fake_audio)

    score = service.compare_video_files(original, candidate, ffmpeg_executable="ffmpeg")
    assert 0.0 <= score <= 1.0
    assert np.isfinite(score)


def test_stream_audio_returns_nothing_when_stream_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from content_id.similarity import streaming

    def fake_output(*_args: object, **_kwargs: object) -> Iterator[bytes]:
        raise _FfmpegStreamError(234, b"Output file does not contain any stream\n")
        yield b""

    monkeypatch.setattr(streaming, "_stream_output", fake_output)
    path = tmp_path / "video-only.mp4"
    path.write_bytes(b"data")
    chunks = list(streaming.stream_audio_samples("/bin/false", path, deadline=10.0))
    assert chunks == []
