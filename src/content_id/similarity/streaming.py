"""Streaming FFmpeg decoders that keep memory bounded for long media."""

from __future__ import annotations

import os
import select
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import AUDIO_WINDOW_SAMPLES, VIDEO_HEIGHT, VIDEO_WIDTH
from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity.backend import (
    _audio_arguments,
    _missing_audio_stream,
    _video_arguments,
    remaining_timeout,
)

_VIDEO_STREAM_CHUNK_FRAMES = 128
_AUDIO_STREAM_CHUNK_WINDOWS = 256


class _FfmpegStreamError(Exception):
    """FFmpeg reported an error after streaming output."""

    def __init__(self, returncode: int, stderr: bytes) -> None:
        """Store the process exit status and captured stderr."""
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(returncode)


def _stream_output(
    executable: str,
    arguments: list[str],
    *,
    deadline: float,
    read_size: int,
) -> Iterator[bytes]:
    """Yield FFmpeg stdout chunks while enforcing the shared deadline."""
    stderr_file = tempfile.TemporaryFile()
    try:
        try:
            process = subprocess.Popen(
                [executable, *arguments],
                stdout=subprocess.PIPE,
                stderr=stderr_file,
            )
        except OSError as error:
            raise MediaAnalysisError(f"ffmpeg invocation failed: {error}") from error
        if process.stdout is None:
            process.kill()
            process.wait()
            raise MediaAnalysisError("ffmpeg stream unavailable")
        descriptor = process.stdout.fileno()
        returncode: int | None = None
        try:
            while True:
                remaining = remaining_timeout(deadline)
                ready, _, _ = select.select([descriptor], [], [], remaining)
                if not ready:
                    raise MediaAnalysisError("media analysis timed out")
                chunk = os.read(descriptor, read_size)
                if not chunk:
                    break
                yield chunk
            try:
                returncode = process.wait(timeout=remaining_timeout(deadline))
            except subprocess.TimeoutExpired as error:
                raise MediaAnalysisError("media analysis timed out") from error
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()
        stderr_file.seek(0)
        stderr = stderr_file.read()
    finally:
        stderr_file.close()
    if returncode != 0 or stderr.strip():
        raise _FfmpegStreamError(returncode if returncode is not None else -1, stderr)


def _take_frames(buffer: bytearray, size: int) -> NDArray[np.uint8]:
    """Remove ``size`` bytes from a buffer and reshape them into RGB frames."""
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    raw = np.frombuffer(bytes(buffer[:size]), dtype=np.uint8)
    del buffer[:size]
    return raw.reshape(raw.size // frame_size, VIDEO_HEIGHT, VIDEO_WIDTH, 3)


def _take_samples(buffer: bytearray, size: int) -> NDArray[np.float64]:
    """Remove an even byte count from a buffer and decode signed PCM samples."""
    raw = bytes(buffer[:size])
    del buffer[:size]
    return np.frombuffer(raw, dtype="<i2").astype(np.float64)


def stream_video_frames(
    executable: str, path: Path, *, deadline: float
) -> Iterator[NDArray[np.uint8]]:
    """Yield decoded RGB frame chunks from the first video stream."""
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    chunk_bytes = frame_size * _VIDEO_STREAM_CHUNK_FRAMES
    buffer = bytearray()
    produced = False
    try:
        for data in _stream_output(
            executable,
            _video_arguments(path),
            deadline=deadline,
            read_size=chunk_bytes,
        ):
            buffer.extend(data)
            if len(buffer) < chunk_bytes:
                continue
            produced = True
            yield _take_frames(buffer, chunk_bytes)
        usable = len(buffer) - (len(buffer) % frame_size)
        if usable > 0:
            produced = True
            yield _take_frames(buffer, usable)
        if buffer or not produced:
            raise MediaAnalysisError(f"cannot decode video file: {path}")
    except _FfmpegStreamError as error:
        raise MediaAnalysisError(f"cannot decode video file: {path}") from error


def stream_audio_samples(
    executable: str, path: Path, *, deadline: float
) -> Iterator[NDArray[np.float64]]:
    """Yield mono PCM chunks aligned to analysis windows when audio exists."""
    window_bytes = AUDIO_WINDOW_SAMPLES * 2
    chunk_bytes = window_bytes * _AUDIO_STREAM_CHUNK_WINDOWS
    buffer = bytearray()
    produced = False
    try:
        for data in _stream_output(
            executable,
            _audio_arguments(path),
            deadline=deadline,
            read_size=chunk_bytes,
        ):
            buffer.extend(data)
            if len(buffer) < chunk_bytes:
                continue
            produced = True
            yield _take_samples(buffer, chunk_bytes)
        usable = len(buffer) - (len(buffer) % 2)
        if usable > 0:
            produced = True
            yield _take_samples(buffer, usable)
        if not produced:
            raise MediaAnalysisError(f"cannot decode audio file: {path}")
    except _FfmpegStreamError as error:
        if error.returncode != 0 and _missing_audio_stream(error.stderr):
            return
        raise MediaAnalysisError(f"cannot decode audio file: {path}") from error
