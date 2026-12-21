"""FFmpeg backend discovery and raw media decoding."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import (
    ALLOWED_INPUT_FORMATS,
    ALLOWED_INPUT_PROTOCOLS,
    AUDIO_SAMPLE_RATE,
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


def remaining_timeout(deadline: float, *, now: float | None = None) -> float:
    """Return seconds left before the comparison deadline.

    Args:
        deadline: Monotonic deadline timestamp.
        now: Optional current timestamp for deterministic tests.

    Returns:
        Positive number of seconds remaining.

    Raises:
        MediaAnalysisError: The deadline has already expired.
    """
    current = time.monotonic() if now is None else now
    remaining = deadline - current
    if remaining <= 0.0:
        raise MediaAnalysisError("media analysis timed out")
    return remaining


def _run_ffmpeg(
    executable: str, arguments: list[str], *, timeout: float
) -> subprocess.CompletedProcess[bytes]:
    """Run FFmpeg with an argv list, captured output and a timeout."""
    try:
        return subprocess.run(
            [executable, *arguments],
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MediaAnalysisError(f"ffmpeg invocation failed: {error}") from error


def _input_arguments(path: Path) -> list[str]:
    """Return restricted FFmpeg input arguments for a local media file."""
    formats = ",".join(ALLOWED_INPUT_FORMATS)
    return [
        "-v",
        "error",
        "-xerror",
        "-nostdin",
        "-protocol_whitelist",
        ALLOWED_INPUT_PROTOCOLS,
        "-format_whitelist",
        formats,
        "-i",
        str(path),
    ]


def _video_arguments(path: Path) -> list[str]:
    """Return FFmpeg arguments that decode sampled RGB video frames."""
    video_filter = f"fps={VIDEO_FPS}:round=up,scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=area"
    return [
        *_input_arguments(path),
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


def _audio_arguments(path: Path) -> list[str]:
    """Return FFmpeg arguments that decode mono PCM audio samples."""
    return [
        *_input_arguments(path),
        "-map",
        "0:a:0?",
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


def decode_video_frames(executable: str, path: Path, *, deadline: float) -> NDArray[np.uint8]:
    """Decode sampled RGB frames from the first video stream.

    Args:
        executable: Path to the FFmpeg binary.
        path: Input media file.
        deadline: Monotonic deadline for the whole comparison.

    Returns:
        Array with shape ``(count, height, width, 3)``.

    Raises:
        MediaAnalysisError: The file has no cleanly decodable video stream.
    """
    result = _run_ffmpeg(executable, _video_arguments(path), timeout=remaining_timeout(deadline))
    frame_size = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    if result.returncode != 0 or result.stderr.strip() or not result.stdout:
        raise MediaAnalysisError(f"cannot decode video file: {path}")
    raw = np.frombuffer(result.stdout, dtype=np.uint8)
    if raw.size == 0 or raw.size % frame_size != 0:
        raise MediaAnalysisError(f"cannot decode video file: {path}")
    return raw.reshape(raw.size // frame_size, VIDEO_HEIGHT, VIDEO_WIDTH, 3)


def _missing_audio_stream(stderr: bytes) -> bool:
    """Return whether FFmpeg reported that no audio stream is mapped."""
    return b"does not contain any stream" in stderr or b"matches no streams" in stderr


def decode_audio_samples(
    executable: str, path: Path, *, deadline: float
) -> NDArray[np.float64] | None:
    """Decode mono PCM samples from the first audio stream when present.

    Args:
        executable: Path to the FFmpeg binary.
        path: Input media file.
        deadline: Monotonic deadline for the whole comparison.

    Returns:
        Mono float samples, or ``None`` when the file has no audio stream.

    Raises:
        MediaAnalysisError: An audio stream exists but cannot be decoded.
    """
    result = _run_ffmpeg(executable, _audio_arguments(path), timeout=remaining_timeout(deadline))
    if result.returncode != 0:
        if _missing_audio_stream(result.stderr):
            return None
        raise MediaAnalysisError(f"cannot decode audio file: {path}")
    if result.stderr.strip():
        raise MediaAnalysisError(f"cannot decode audio file: {path}")
    usable = result.stdout[: len(result.stdout) - (len(result.stdout) % 2)]
    if not usable:
        raise MediaAnalysisError(f"cannot decode audio file: {path}")
    return np.frombuffer(usable, dtype="<i2").astype(np.float64)
