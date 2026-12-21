import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from content_id.constants.media import MAX_VIDEO_FRAMES, TOTAL_TIMEOUT_SECONDS
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.backend import (
    decode_audio_samples,
    decode_video_frames,
    remaining_timeout,
    resolve_ffmpeg,
)
from content_id.similarity.features import video_features


def _deadline() -> float:
    return time.monotonic() + TOTAL_TIMEOUT_SECONDS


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


def test_remaining_timeout_respects_total_budget() -> None:
    assert TOTAL_TIMEOUT_SECONDS < 300.0
    assert remaining_timeout(100.0, now=40.0) == pytest.approx(60.0)
    with pytest.raises(MediaAnalysisError, match="timed out"):
        remaining_timeout(100.0, now=100.0)


def test_decode_invalid_file_raises_analysis_error(tmp_path: Path) -> None:
    invalid = tmp_path / "README.md"
    invalid.write_text("not a video")

    with pytest.raises(MediaAnalysisError):
        decode_video_frames("/bin/false", invalid, deadline=_deadline())


def test_decode_audio_returns_none_when_stream_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "video-only.mp4"
    media.write_bytes(b"data")
    result = subprocess.CompletedProcess(
        args=["ffmpeg"],
        returncode=234,
        stdout=b"",
        stderr=b"Output file does not contain any stream\n",
    )
    monkeypatch.setattr(
        "content_id.similarity.backend._run_ffmpeg",
        lambda *_args, **_kwargs: result,
    )

    assert decode_audio_samples("/bin/false", media, deadline=_deadline()) is None


@pytest.mark.parametrize(
    ("returncode", "stderr"),
    [
        (234, b"Error while decoding stream #0:1\n"),
        (0, b"Error while decoding stream #0:1\n"),
        (0, b""),
    ],
)
def test_decode_audio_rejects_broken_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stderr: bytes,
) -> None:
    media = tmp_path / "broken-audio.mp4"
    media.write_bytes(b"data")
    result = subprocess.CompletedProcess(
        args=["ffmpeg"],
        returncode=returncode,
        stdout=b"",
        stderr=stderr,
    )
    monkeypatch.setattr(
        "content_id.similarity.backend._run_ffmpeg",
        lambda *_args, **_kwargs: result,
    )

    with pytest.raises(MediaAnalysisError, match="cannot decode audio file"):
        decode_audio_samples("/bin/false", media, deadline=_deadline())


def test_decode_functions_translate_missing_executable(tmp_path: Path) -> None:
    media = tmp_path / "input.mp4"
    media.write_bytes(b"data")

    with pytest.raises(MediaAnalysisError):
        decode_video_frames(str(tmp_path / "missing-ffmpeg"), media, deadline=_deadline())
    with pytest.raises(MediaAnalysisError):
        decode_audio_samples(str(tmp_path / "missing-ffmpeg"), media, deadline=_deadline())


def test_video_features_accept_one_frame() -> None:
    frame = np.zeros((1, 4, 4, 3), dtype=np.uint8)
    frame[0, :, :, 0] = 100
    patterns, colors, contrast = video_features(frame)
    assert patterns.shape == (1, 16)
    assert colors.shape == (1, 3)
    assert contrast.shape == (1,)


@pytest.mark.parametrize("kind", ["video", "audio"])
def test_decode_restricts_protocols_and_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    media = tmp_path / "input.mp4"
    media.write_bytes(b"data")
    captured: list[str] = []

    def fake_run(
        _executable: str, arguments: list[str], *, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        assert timeout > 0.0
        captured.extend(arguments)
        return subprocess.CompletedProcess(
            args=["ffmpeg"],
            returncode=234,
            stdout=b"",
            stderr=b"Format not on whitelist\n",
        )

    monkeypatch.setattr("content_id.similarity.backend._run_ffmpeg", fake_run)

    with pytest.raises(MediaAnalysisError):
        if kind == "video":
            decode_video_frames("/bin/false", media, deadline=_deadline())
        else:
            decode_audio_samples("/bin/false", media, deadline=_deadline())

    protocol_index = captured.index("-protocol_whitelist")
    assert captured[protocol_index + 1] == "file"
    format_index = captured.index("-format_whitelist")
    formats = set(captured[format_index + 1].split(","))
    assert "mov" in formats
    assert "hls" not in formats
    assert "concat" not in formats
    assert "dash" not in formats
    if kind == "video":
        frames_index = captured.index("-frames:v")
        assert captured[frames_index + 1] == str(MAX_VIDEO_FRAMES + 1)
    else:
        assert "-t" in captured
