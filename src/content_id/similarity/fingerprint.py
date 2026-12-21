"""Versioned compact media fingerprints and scoring by stored features."""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from content_id.constants.media import FINGERPRINT_FORMAT_VERSION, TOTAL_TIMEOUT_SECONDS
from content_id.exceptions.similarity import FingerprintFormatError
from content_id.schemas.content_id.fingerprint import MediaFingerprint
from content_id.similarity.alignment import _normalize_rows
from content_id.similarity.features import combine_similarity
from content_id.similarity.service import (
    _audio_similarity,
    _decode_audio_features,
    _decode_video_features,
    _file_sha256,
    _video_similarity,
)

_FloatArray = NDArray[np.float64]
_MAGIC = b"CIDF"
_HEADER = struct.Struct("<4sB32sIIIIB")
_SHA256_SIZE = 32
_UNIT_SCALE = 127.0
_CONTRAST_SCALE = 100.0
_MAX_CONTRAST = 655.35
_ZLIB_LEVEL = 9
_MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024
_MAX_FRAMES = 8192
_MAX_PATTERN_COLUMNS = 4096
_MAX_AUDIO_ROWS = 8192
_MAX_AUDIO_COLUMNS = 512


def _quantize_unit(rows: _FloatArray) -> NDArray[np.int8]:
    """Quantize normalized feature rows to signed bytes."""
    scaled = np.rint(np.clip(rows, -1.0, 1.0) * _UNIT_SCALE)
    return scaled.astype(np.int8)


def _dequantize_unit(raw: memoryview, rows: int, columns: int) -> _FloatArray:
    """Decode signed feature bytes into normalized float64 rows."""
    values = np.frombuffer(raw, dtype=np.int8).astype(np.float64).reshape(rows, columns)
    return _normalize_rows(values / _UNIT_SCALE)


def _validate_fingerprint_shapes(fingerprint: MediaFingerprint) -> tuple[int, int, int, int]:
    """Validate array shapes before serialization and return their dimensions."""
    if fingerprint.patterns.ndim != 2 or fingerprint.colors.ndim != 2:
        raise FingerprintFormatError("invalid fingerprint array shapes")
    frames = int(fingerprint.patterns.shape[0])
    columns = int(fingerprint.patterns.shape[1])
    if fingerprint.colors.shape != (frames, 3):
        raise FingerprintFormatError("fingerprint color shape does not match frames")
    if fingerprint.contrast.shape != (frames,):
        raise FingerprintFormatError("fingerprint contrast shape does not match frames")
    if fingerprint.audio is None:
        audio_rows, audio_columns = 0, 0
    else:
        if fingerprint.audio.ndim != 2:
            raise FingerprintFormatError("fingerprint audio must be a matrix")
        audio_rows = int(fingerprint.audio.shape[0])
        audio_columns = int(fingerprint.audio.shape[1])
    _validate_dimensions(frames, columns, audio_rows, audio_columns)
    payload_size = _HEADER.size + frames * (columns + 5) + audio_rows * audio_columns
    if payload_size > _MAX_DECOMPRESSED_BYTES:
        raise FingerprintFormatError("fingerprint payload exceeds maximum size")
    return frames, columns, audio_rows, audio_columns


def _encode_sha256(digest: str) -> bytes:
    """Decode a hexadecimal SHA-256 digest into fixed-size bytes."""
    try:
        raw = bytes.fromhex(digest)
    except ValueError as error:
        raise FingerprintFormatError("invalid fingerprint sha256 digest") from error
    if len(raw) != _SHA256_SIZE:
        raise FingerprintFormatError("invalid fingerprint sha256 digest length")
    return raw


def encode_fingerprint(fingerprint: MediaFingerprint) -> bytes:
    """Serialize a fingerprinted media sample into compact compressed bytes.

    Args:
        fingerprint: Extracted media features and source SHA-256 digest.

    Returns:
        Versioned compact binary representation without raw float64 arrays.

    Raises:
        FingerprintFormatError: The fingerprint arrays or digest are malformed.
    """
    frames, columns, audio_rows, audio_columns = _validate_fingerprint_shapes(fingerprint)
    sha_bytes = _encode_sha256(fingerprint.sha256)
    has_audio = 1 if fingerprint.audio is not None else 0
    header = _HEADER.pack(
        _MAGIC,
        int(fingerprint.format_version),
        sha_bytes,
        frames,
        columns,
        audio_rows,
        audio_columns,
        has_audio,
    )
    colors = np.rint(np.clip(fingerprint.colors, 0.0, 255.0)).astype(np.uint8)
    contrast = np.rint(np.clip(fingerprint.contrast, 0.0, _MAX_CONTRAST) * _CONTRAST_SCALE).astype(
        "<u2"
    )
    parts = [
        header,
        _quantize_unit(fingerprint.patterns).tobytes(),
        colors.tobytes(),
        contrast.tobytes(),
    ]
    if fingerprint.audio is not None:
        parts.append(_quantize_unit(fingerprint.audio).tobytes())
    return zlib.compress(b"".join(parts), level=_ZLIB_LEVEL)


def _decompress_bounded(data: bytes) -> bytes:
    """Decompress fingerprint bytes with a hard output size limit.

    Raises:
        FingerprintFormatError: The compressed stream is corrupt, truncated or too large.
    """
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(data, _MAX_DECOMPRESSED_BYTES + 1)
    except zlib.error as error:
        raise FingerprintFormatError("invalid fingerprint data: cannot decompress") from error
    if len(raw) > _MAX_DECOMPRESSED_BYTES or decompressor.unconsumed_tail:
        raise FingerprintFormatError("invalid fingerprint data: decompressed size exceeds limit")
    if not decompressor.eof:
        raise FingerprintFormatError("invalid fingerprint data: truncated compressed stream")
    return raw


def _validate_dimensions(frames: int, columns: int, audio_rows: int, audio_columns: int) -> None:
    """Reject header dimensions outside supported fingerprint bounds."""
    if (
        frames > _MAX_FRAMES
        or columns > _MAX_PATTERN_COLUMNS
        or audio_rows > _MAX_AUDIO_ROWS
        or audio_columns > _MAX_AUDIO_COLUMNS
    ):
        raise FingerprintFormatError("invalid fingerprint data: dimensions exceed limit")


def _unpack_header(raw: bytes) -> tuple[int, str, int, int, int, int, bool]:
    """Validate and unpack the fingerprint header fields."""
    if len(raw) < _HEADER.size:
        raise FingerprintFormatError("invalid fingerprint data: truncated header")
    (
        magic,
        version,
        sha_bytes,
        frames,
        columns,
        audio_rows,
        audio_columns,
        has_audio,
    ) = _HEADER.unpack_from(raw, 0)
    if magic != _MAGIC:
        raise FingerprintFormatError("invalid fingerprint data: bad magic")
    if version != FINGERPRINT_FORMAT_VERSION:
        raise FingerprintFormatError(f"unsupported fingerprint format version: {version}")
    if has_audio not in (0, 1):
        raise FingerprintFormatError("invalid fingerprint data: bad audio flag")
    _validate_dimensions(int(frames), int(columns), int(audio_rows), int(audio_columns))
    return (
        int(version),
        sha_bytes.hex(),
        int(frames),
        int(columns),
        int(audio_rows),
        int(audio_columns),
        bool(has_audio),
    )


def decode_fingerprint(data: bytes) -> MediaFingerprint:
    """Decode serialized fingerprint bytes into media feature arrays.

    Args:
        data: Bytes produced by :func:`encode_fingerprint`.

    Returns:
        Fingerprint with version, digest and approximate float64 features.

    Raises:
        FingerprintFormatError: The data is corrupted or uses an unsupported version.
    """
    raw = _decompress_bounded(data)
    version, sha256, frames, columns, audio_rows, audio_columns, has_audio = _unpack_header(raw)
    audio_size = audio_rows * audio_columns if has_audio else 0
    expected = _HEADER.size + frames * columns + frames * 3 + frames * 2 + audio_size
    if expected > _MAX_DECOMPRESSED_BYTES:
        raise FingerprintFormatError("invalid fingerprint data: payload size exceeds limit")
    if len(raw) != expected:
        raise FingerprintFormatError("invalid fingerprint data: payload length mismatch")
    view = memoryview(raw)
    offset = _HEADER.size
    patterns = _dequantize_unit(view[offset : offset + frames * columns], frames, columns)
    offset += frames * columns
    colors_raw = np.frombuffer(view[offset : offset + frames * 3], dtype=np.uint8)
    colors = colors_raw.astype(np.float64).reshape(frames, 3)
    offset += frames * 3
    contrast_raw = np.frombuffer(view[offset : offset + frames * 2], dtype="<u2")
    contrast = contrast_raw.astype(np.float64) / _CONTRAST_SCALE
    offset += frames * 2
    audio: _FloatArray | None = None
    if has_audio:
        audio = _dequantize_unit(view[offset : offset + audio_size], audio_rows, audio_columns)
    return MediaFingerprint(
        format_version=version,
        sha256=sha256,
        patterns=patterns,
        colors=colors,
        contrast=contrast,
        audio=audio,
    )


def extract_fingerprint(
    path: Path,
    *,
    ffmpeg_executable: str,
    deadline: float | None = None,
) -> MediaFingerprint:
    """Decode a media file once and extract its compact fingerprint.

    Args:
        path: Path to the media file to decode.
        ffmpeg_executable: Path to an executable FFmpeg binary.
        deadline: Optional monotonic deadline; defaults to the shared timeout.

    Returns:
        Fingerprint with version 1 features and the source SHA-256 digest.

    Raises:
        MediaAnalysisError: The file cannot be decoded as video or audio.
    """
    effective_deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS if deadline is None else deadline
    patterns, colors, contrast = _decode_video_features(ffmpeg_executable, path, effective_deadline)
    audio = _decode_audio_features(ffmpeg_executable, path, effective_deadline)
    return MediaFingerprint(
        format_version=FINGERPRINT_FORMAT_VERSION,
        sha256=_file_sha256(path),
        patterns=patterns,
        colors=colors,
        contrast=contrast,
        audio=audio,
    )


def compare_fingerprints(
    original: MediaFingerprint,
    candidate: MediaFingerprint,
    *,
    deadline: float | None = None,
) -> float:
    """Compare two fingerprints with the same scoring rules as ``check``.

    Args:
        original: Stored reference fingerprint.
        candidate: Newly extracted candidate fingerprint.
        deadline: Optional monotonic deadline; defaults to the shared timeout.

    Returns:
        Finite similarity score in ``0..1``; matching SHA-256 yields ``1.0``.
    """
    if original.sha256 == candidate.sha256:
        return 1.0
    effective_deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS if deadline is None else deadline
    original_video = (original.patterns, original.colors, original.contrast)
    candidate_video = (candidate.patterns, candidate.colors, candidate.contrast)
    if original.patterns.shape[1] > 0 and original.patterns.shape[1] == candidate.patterns.shape[1]:
        video_score = _video_similarity(original_video, candidate_video, effective_deadline)
    else:
        video_score = 0.0
    if (
        original.audio is not None
        and candidate.audio is not None
        and original.audio.shape[1] > 0
        and original.audio.shape[1] == candidate.audio.shape[1]
    ):
        audio_score = _audio_similarity(original.audio, candidate.audio, effective_deadline)
    else:
        audio_score = None
    return float(combine_similarity(video_score, audio_score))
