import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from content_id.constants.media import (
    AUDIO_WINDOW_SAMPLES,
    TOTAL_TIMEOUT_SECONDS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity import backend
from content_id.similarity.backend import (
    _FfmpegStreamError,
    remaining_timeout,
    resolve_ffmpeg,
    stream_audio_samples,
    stream_video_frames,
)
from content_id.similarity.features import video_features


def _deadline() -> float:
    return time.monotonic() + TOTAL_TIMEOUT_SECONDS


def _failing_stream(*_args: object, **_kwargs: object) -> Iterator[bytes]:
    raise _FfmpegStreamError(1, b"decode failure\n")
    yield b""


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
        list(stream_video_frames("/bin/false", invalid, deadline=_deadline()))


def test_stream_audio_returns_nothing_when_stream_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "video-only.mp4"
    path.write_bytes(b"data")

    def fake_output(*_args: object, **_kwargs: object) -> Iterator[bytes]:
        raise _FfmpegStreamError(234, b"Output file does not contain any stream\n")
        yield b""

    monkeypatch.setattr(backend, "_stream_output", fake_output)

    assert list(stream_audio_samples("/bin/false", path, deadline=_deadline())) == []


@pytest.mark.parametrize(
    ("returncode", "stderr"),
    [
        (234, b"Error while decoding stream #0:1\n"),
        (0, b"Error while decoding stream #0:1\n"),
        (0, b""),
    ],
)
def test_stream_audio_rejects_broken_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stderr: bytes,
) -> None:
    path = tmp_path / "broken-audio.mp4"
    path.write_bytes(b"data")

    def fake_output(*_args: object, **_kwargs: object) -> Iterator[bytes]:
        if returncode or stderr:
            raise _FfmpegStreamError(returncode, stderr)
        yield b""

    monkeypatch.setattr(backend, "_stream_output", fake_output)

    with pytest.raises(MediaAnalysisError, match="cannot decode audio file"):
        list(stream_audio_samples("/bin/false", path, deadline=_deadline()))


def test_stream_functions_translate_missing_executable(tmp_path: Path) -> None:
    path = tmp_path / "input.mp4"
    path.write_bytes(b"data")
    missing = str(tmp_path / "missing-ffmpeg")

    with pytest.raises(MediaAnalysisError, match="ffmpeg invocation failed"):
        list(stream_video_frames(missing, path, deadline=_deadline()))
    with pytest.raises(MediaAnalysisError, match="ffmpeg invocation failed"):
        list(stream_audio_samples(missing, path, deadline=_deadline()))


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
    path = tmp_path / "input.mp4"
    path.write_bytes(b"data")
    captured: list[str] = []

    def fake_stream(
        _executable: str, arguments: list[str], *, deadline: float, read_size: int
    ) -> Iterator[bytes]:
        assert deadline > 0.0
        assert read_size > 0
        captured.extend(arguments)
        if False:
            yield b""

    monkeypatch.setattr(backend, "_stream_output", fake_stream)

    with pytest.raises(MediaAnalysisError):
        if kind == "video":
            list(stream_video_frames("/bin/false", path, deadline=_deadline()))
        else:
            list(stream_audio_samples("/bin/false", path, deadline=_deadline()))

    protocol_index = captured.index("-protocol_whitelist")
    assert captured[protocol_index + 1] == "file"
    format_index = captured.index("-format_whitelist")
    formats = set(captured[format_index + 1].split(","))
    assert "mov" in formats
    assert "hls" not in formats
    assert "concat" not in formats
    assert "dash" not in formats


def test_stream_video_frames_yields_full_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    payload = b"\x07" * (frame_size * 2)
    monkeypatch.setattr(backend, "_stream_output", lambda *_a, **_k: iter([payload]))
    path = tmp_path / "video.mp4"
    path.write_bytes(b"data")

    chunks = list(stream_video_frames("/bin/false", path, deadline=_deadline()))

    assert len(chunks) == 1
    assert chunks[0].shape == (2, VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    assert int(chunks[0][0, 0, 0, 0]) == 7


def test_stream_video_rejects_partial_and_failed_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"data")
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3

    monkeypatch.setattr(backend, "_stream_output", _failing_stream)
    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        list(stream_video_frames("/bin/false", path, deadline=_deadline()))
    partial = (b"\x00" * frame_size) + b"\x01"
    monkeypatch.setattr(backend, "_stream_output", lambda *_a, **_k: iter([partial]))
    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        list(stream_video_frames("/bin/false", path, deadline=_deadline()))


def test_stream_functions_enforce_deadline_and_chunk_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "media.mp4"
    path.write_bytes(b"data")
    expired = time.monotonic() - 1.0

    with pytest.raises(MediaAnalysisError, match="timed out"):
        list(stream_video_frames("/bin/true", path, deadline=expired))
    with pytest.raises(MediaAnalysisError, match="timed out"):
        list(stream_audio_samples("/bin/true", path, deadline=expired))
    monkeypatch.setattr(backend, "_AUDIO_STREAM_CHUNK_WINDOWS", 1)
    samples = np.arange(1, AUDIO_WINDOW_SAMPLES * 2 + 1, dtype="<i2").tobytes()
    monkeypatch.setattr(backend, "_stream_output", lambda *_a, **_k: iter([samples]))
    chunks = list(stream_audio_samples("/bin/false", path, deadline=_deadline()))
    assert [chunk.shape for chunk in chunks] == [
        (AUDIO_WINDOW_SAMPLES,),
        (AUDIO_WINDOW_SAMPLES,),
    ]
