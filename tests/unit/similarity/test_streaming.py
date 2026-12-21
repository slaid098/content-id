import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from content_id.constants.media import AUDIO_WINDOW_SAMPLES, VIDEO_HEIGHT, VIDEO_WIDTH
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity import streaming
from content_id.similarity.streaming import _FfmpegStreamError


def _failing_stream(*_args: object, **_kwargs: object) -> Iterator[bytes]:
    raise _FfmpegStreamError(1, b"decode failure\n")
    yield b""


def test_stream_video_frames_yields_full_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    payload = b"\x07" * (frame_size * 2)
    monkeypatch.setattr(streaming, "_stream_output", lambda *_a, **_k: iter([payload]))
    path = tmp_path / "video.mp4"
    path.write_bytes(b"data")

    chunks = list(
        streaming.stream_video_frames("/bin/false", path, deadline=time.monotonic() + 10.0)
    )

    assert len(chunks) == 1
    assert chunks[0].shape == (2, VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    assert int(chunks[0][0, 0, 0, 0]) == 7


def test_stream_video_frames_rejects_partial_or_failed_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"data")
    deadline = time.monotonic() + 10.0

    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        list(streaming.stream_video_frames("/bin/false", path, deadline=deadline))
    monkeypatch.setattr(streaming, "_stream_output", _failing_stream)
    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        list(streaming.stream_video_frames("/bin/false", path, deadline=deadline))
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    partial = (b"\x00" * frame_size) + b"\x01"
    monkeypatch.setattr(streaming, "_stream_output", lambda *_a, **_k: iter([partial]))
    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        list(streaming.stream_video_frames("/bin/false", path, deadline=deadline))


def test_stream_functions_enforce_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"data")
    expired = time.monotonic() - 1.0

    with pytest.raises(MediaAnalysisError, match="timed out"):
        list(streaming.stream_video_frames("/bin/true", path, deadline=expired))
    with pytest.raises(MediaAnalysisError, match="timed out"):
        list(streaming.stream_audio_samples("/bin/true", path, deadline=expired))
    with pytest.raises(MediaAnalysisError, match="ffmpeg invocation failed"):
        list(
            streaming.stream_video_frames(
                str(tmp_path / "missing-ffmpeg"), path, deadline=time.monotonic() + 10.0
            )
        )
    monkeypatch.setattr(streaming, "_AUDIO_STREAM_CHUNK_WINDOWS", 1)
    samples = np.arange(1, AUDIO_WINDOW_SAMPLES * 2 + 1, dtype="<i2").tobytes()
    monkeypatch.setattr(streaming, "_stream_output", lambda *_a, **_k: iter([samples]))
    chunks = list(
        streaming.stream_audio_samples("/bin/false", path, deadline=time.monotonic() + 10.0)
    )
    assert [chunk.shape for chunk in chunks] == [
        (AUDIO_WINDOW_SAMPLES,),
        (AUDIO_WINDOW_SAMPLES,),
    ]


def test_stream_audio_rejects_empty_and_broken_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "audio.mp4"
    path.write_bytes(b"data")
    deadline = time.monotonic() + 10.0

    monkeypatch.setattr(streaming, "_stream_output", lambda *_a, **_k: iter([]))
    with pytest.raises(MediaAnalysisError, match="cannot decode audio file"):
        list(streaming.stream_audio_samples("/bin/false", path, deadline=deadline))
    monkeypatch.setattr(streaming, "_stream_output", _failing_stream)
    with pytest.raises(MediaAnalysisError, match="cannot decode audio file"):
        list(streaming.stream_audio_samples("/bin/false", path, deadline=deadline))
