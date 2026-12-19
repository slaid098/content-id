from pathlib import Path

import numpy as np
import pytest

from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.backend import (
    decode_audio_samples,
    decode_video_frames,
    resolve_ffmpeg,
)
from content_id.similarity.features import video_features


def test_resolve_ffmpeg_returns_none_when_executable_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(tmp_path / "missing-ffmpeg"))

    assert resolve_ffmpeg() is None


def test_resolve_ffmpeg_returns_none_when_library_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> str:
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr("content_id.similarity.backend.imageio_ffmpeg.get_ffmpeg_exe", fail)

    assert resolve_ffmpeg() is None


def test_resolve_ffmpeg_returns_none_for_non_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = tmp_path / "ffmpeg"
    candidate.write_text("not executable")
    candidate.chmod(0o644)
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(candidate))

    assert resolve_ffmpeg() is None


def test_decode_invalid_file_raises_analysis_error(tmp_path: Path) -> None:
    invalid = tmp_path / "README.md"
    invalid.write_text("not a video")

    with pytest.raises(MediaAnalysisError):
        decode_video_frames("/bin/false", invalid)


def test_decode_audio_returns_none_for_invalid_file(tmp_path: Path) -> None:
    invalid = tmp_path / "empty.mp4"
    invalid.write_bytes(b"")

    assert decode_audio_samples("/bin/false", invalid) is None


def test_decode_functions_translate_missing_executable(tmp_path: Path) -> None:
    media = tmp_path / "input.mp4"
    media.write_bytes(b"data")

    with pytest.raises(MediaAnalysisError):
        decode_video_frames(str(tmp_path / "missing-ffmpeg"), media)
    with pytest.raises(MediaAnalysisError):
        decode_audio_samples(str(tmp_path / "missing-ffmpeg"), media)


def test_video_features_accept_one_frame() -> None:
    frame = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    frame[0, :, :, 0] = 100
    features = video_features(frame)
    assert features.shape == (1, 16)
