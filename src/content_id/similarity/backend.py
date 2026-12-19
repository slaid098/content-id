"""FFmpeg backend discovery and raw media decoding."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import (
    AUDIO_SAMPLE_RATE,
    FFMPEG_TIMEOUT_SECONDS,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)
from content_id.exceptions.cli import MediaAnalysisError


def resolve_ffmpeg() -> str | None:
    """Locate an executable FFmpeg binary from imageio-ffmpeg.

    Returns:
        Absolute or configured executable path, or ``None`` when unavailable.
    """
    try:
        executable = str(imageio_ffmpeg.get_ffmpeg_exe())
    except (RuntimeError, OSError):
        return None
    if not executable:
        return None
    path = Path(executable)
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    return str(path)


def _run_ffmpeg(executable: str, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run FFmpeg with an argv list and captured output."""
    try:
        return subprocess.run(
            [executable, *arguments],
            capture_output=True,
            check=False,
            timeout=FFMPEG_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MediaAnalysisError(f"ffmpeg invocation failed: {error}") from error


def decode_video_frames(executable: str, path: Path) -> NDArray[np.uint8]:
    """Decode sampled RGB frames from the first video stream.

    Args:
        executable: Path to the FFmpeg binary.
        path: Input media file.

    Returns:
        Array with shape ``(count, height, width, 3)``.

    Raises:
        MediaAnalysisError: The file has no decodable video stream.
    """
    video_filter = f"fps={VIDEO_FPS}:round=up,scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=area"
    arguments = [
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        video_filter,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    result = _run_ffmpeg(executable, arguments)
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    if result.returncode != 0 or not result.stdout:
        raise MediaAnalysisError(f"cannot decode video file: {path}")
    raw = np.frombuffer(result.stdout, dtype=np.uint8)
    if raw.size == 0 or raw.size % frame_size != 0:
        raise MediaAnalysisError(f"cannot decode video file: {path}")
    count = raw.size // frame_size
    return raw.reshape(count, VIDEO_HEIGHT, VIDEO_WIDTH, 3)


def decode_audio_samples(executable: str, path: Path) -> NDArray[np.float64] | None:
    """Decode mono PCM samples from the first audio stream when present.

    Args:
        executable: Path to the FFmpeg binary.
        path: Input media file.

    Returns:
        Mono float samples, or ``None`` when the file has no usable audio.
    """
    arguments = [
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    result = _run_ffmpeg(executable, arguments)
    if result.returncode != 0 or not result.stdout:
        return None
    usable = result.stdout[: len(result.stdout) - (len(result.stdout) % 2)]
    if not usable:
        return None
    return np.frombuffer(usable, dtype="<i2").astype(np.float64)
