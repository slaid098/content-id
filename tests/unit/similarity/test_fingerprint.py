"""Unit tests for versioned compact media fingerprint serialization."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from content_id.constants.media import FINGERPRINT_FORMAT_VERSION
from content_id.exceptions.similarity import FingerprintFormatError
from content_id.schemas.content_id.fingerprint import MediaFingerprint
from content_id.similarity import compare_fingerprints, decode_fingerprint, encode_fingerprint


def _sample_fingerprint(
    *,
    sha256: str = "a" * 64,
    version: int = FINGERPRINT_FORMAT_VERSION,
    with_audio: bool = True,
) -> MediaFingerprint:
    frames = 4
    patterns = np.zeros((frames, 16), dtype=np.float64)
    for index in range(frames):
        patterns[index, index] = 1.0
    colors = np.array(
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [70.0, 80.0, 90.0], [100.0, 110.0, 120.0]]
    )
    contrast = np.array([5.25, 20.5, 40.0, 60.75], dtype=np.float64)
    audio = np.full((3, 8), 0.25 * np.sqrt(2.0), dtype=np.float64) if with_audio else None
    return MediaFingerprint(
        format_version=version,
        sha256=sha256,
        patterns=patterns,
        colors=colors,
        contrast=contrast,
        audio=audio,
    )


def test_roundtrip_preserves_digest_version_and_approximate_features() -> None:
    original = _sample_fingerprint()

    restored = decode_fingerprint(encode_fingerprint(original))

    assert restored.format_version == FINGERPRINT_FORMAT_VERSION
    assert restored.sha256 == original.sha256
    assert restored.patterns.shape == original.patterns.shape
    assert restored.colors.shape == original.colors.shape
    assert restored.contrast.shape == original.contrast.shape
    assert np.allclose(restored.patterns, original.patterns, atol=0.02)
    assert np.allclose(restored.colors, original.colors, atol=1.0)
    assert np.allclose(restored.contrast, original.contrast, atol=0.02)
    assert restored.audio is not None
    assert restored.audio.shape == original.audio.shape
    assert np.allclose(restored.audio, original.audio, atol=0.02)
    assert compare_fingerprints(restored, restored) == 1.0


def test_roundtrip_handles_missing_audio() -> None:
    restored = decode_fingerprint(encode_fingerprint(_sample_fingerprint(with_audio=False)))

    assert restored.audio is None


def test_fingerprint_for_twenty_second_clip_stays_within_compact_budget() -> None:
    generator = np.random.default_rng(11)
    patterns = generator.normal(size=(40, 1024))
    patterns /= np.linalg.norm(patterns, axis=1, keepdims=True)
    audio = generator.normal(size=(80, 64))
    audio /= np.linalg.norm(audio, axis=1, keepdims=True)
    fingerprint = MediaFingerprint(
        format_version=FINGERPRINT_FORMAT_VERSION,
        sha256="b" * 64,
        patterns=patterns,
        colors=generator.uniform(0.0, 255.0, size=(40, 3)),
        contrast=generator.uniform(0.0, 100.0, size=(40,)),
        audio=audio,
    )

    encoded = encode_fingerprint(fingerprint)

    assert len(encoded) <= 64 * 1024
    assert len(encoded) < patterns.nbytes


def test_decode_rejects_unsupported_format_version_explicitly() -> None:
    encoded = encode_fingerprint(_sample_fingerprint(version=2))

    with pytest.raises(FingerprintFormatError, match="unsupported fingerprint format version: 2"):
        decode_fingerprint(encoded)


@pytest.mark.parametrize(
    "payload",
    [
        b"not-zlib",
        zlib.compress(b"too-short"),
        zlib.compress(b"BAD!" + b"\x00" * 100),
    ],
)
def test_decode_rejects_corrupted_payloads(payload: bytes) -> None:
    with pytest.raises(FingerprintFormatError):
        decode_fingerprint(payload)


def test_decode_rejects_decompression_above_limit() -> None:
    oversized = zlib.compress(b"\x00" * (5 * 1024 * 1024), level=9)

    with pytest.raises(FingerprintFormatError, match="decompressed size exceeds limit"):
        decode_fingerprint(oversized)


def test_encode_rejects_dimensions_and_payload_above_decode_limits() -> None:
    oversized_frame = MediaFingerprint(
        format_version=FINGERPRINT_FORMAT_VERSION,
        sha256="e" * 64,
        patterns=np.zeros((1, 4097), dtype=np.float64),
        colors=np.zeros((1, 3), dtype=np.float64),
        contrast=np.zeros((1,), dtype=np.float64),
        audio=None,
    )
    oversized_payload = MediaFingerprint(
        format_version=FINGERPRINT_FORMAT_VERSION,
        sha256="f" * 64,
        patterns=np.zeros((4096, 1024), dtype=np.float64),
        colors=np.zeros((4096, 3), dtype=np.float64),
        contrast=np.zeros((4096,), dtype=np.float64),
        audio=None,
    )

    with pytest.raises(FingerprintFormatError, match="dimensions exceed limit"):
        encode_fingerprint(oversized_frame)
    with pytest.raises(FingerprintFormatError, match="payload exceeds maximum size"):
        encode_fingerprint(oversized_payload)


def test_encode_and_decode_roundtrip_at_payload_boundary() -> None:
    frames, columns = 1022, 4096
    fingerprint = MediaFingerprint(
        format_version=FINGERPRINT_FORMAT_VERSION,
        sha256="9" * 64,
        patterns=np.zeros((frames, columns), dtype=np.float64),
        colors=np.zeros((frames, 3), dtype=np.float64),
        contrast=np.zeros((frames,), dtype=np.float64),
        audio=None,
    )

    restored = decode_fingerprint(encode_fingerprint(fingerprint))

    assert restored.patterns.shape == (frames, columns)
    assert restored.colors.shape == (frames, 3)


def test_decode_rejects_header_dimensions_above_limit() -> None:
    raw = bytearray(zlib.decompress(encode_fingerprint(_sample_fingerprint())))
    # Header layout: magic (4), version (1), sha (32), then four uint32 fields.
    raw[37:41] = (9000).to_bytes(4, "little")

    with pytest.raises(FingerprintFormatError, match="dimensions exceed limit"):
        decode_fingerprint(zlib.compress(bytes(raw)))


def test_encode_rejects_malformed_shapes_and_digest() -> None:
    original = _sample_fingerprint()
    bad_colors = MediaFingerprint(
        format_version=original.format_version,
        sha256=original.sha256,
        patterns=original.patterns,
        colors=np.zeros((2, 3)),
        contrast=original.contrast,
        audio=original.audio,
    )
    bad_contrast = MediaFingerprint(
        format_version=original.format_version,
        sha256=original.sha256,
        patterns=original.patterns,
        colors=original.colors,
        contrast=np.zeros((2,)),
        audio=original.audio,
    )
    bad_audio = MediaFingerprint(
        format_version=original.format_version,
        sha256=original.sha256,
        patterns=original.patterns,
        colors=original.colors,
        contrast=original.contrast,
        audio=np.zeros((2,)),
    )
    bad_digest = MediaFingerprint(
        format_version=original.format_version,
        sha256="xyz",
        patterns=original.patterns,
        colors=original.colors,
        contrast=original.contrast,
        audio=None,
    )
    with pytest.raises(FingerprintFormatError):
        encode_fingerprint(bad_colors)
    with pytest.raises(FingerprintFormatError):
        encode_fingerprint(bad_contrast)
    with pytest.raises(FingerprintFormatError):
        encode_fingerprint(bad_audio)
    with pytest.raises(FingerprintFormatError):
        encode_fingerprint(bad_digest)


def test_decode_rejects_truncated_header_and_bad_audio_flag() -> None:
    valid = encode_fingerprint(_sample_fingerprint(with_audio=False))
    raw = bytearray(zlib.decompress(valid))
    # Header layout: magic (4), version (1), sha (32), four ints (16), flag (1).
    header_flag_offset = 53
    raw[header_flag_offset] = 2
    with pytest.raises(FingerprintFormatError, match="bad audio flag"):
        decode_fingerprint(zlib.compress(bytes(raw)))
    with pytest.raises(FingerprintFormatError, match="truncated header"):
        decode_fingerprint(zlib.compress(bytes(raw[:10])))


def test_decode_rejects_header_version_mismatch() -> None:
    encoded = encode_fingerprint(_sample_fingerprint(version=3))

    with pytest.raises(FingerprintFormatError, match="unsupported fingerprint format version: 3"):
        decode_fingerprint(encoded)


def test_compare_fingerprints_uses_sha_match_and_audio_rules() -> None:
    first = _sample_fingerprint(sha256="c" * 64)
    same_bytes = MediaFingerprint(
        format_version=first.format_version,
        sha256=first.sha256,
        patterns=np.zeros_like(first.patterns),
        colors=np.zeros_like(first.colors),
        contrast=np.zeros_like(first.contrast),
        audio=None,
    )
    different = _sample_fingerprint(sha256="d" * 64, with_audio=False)

    assert compare_fingerprints(first, same_bytes) == 1.0
    score = compare_fingerprints(first, different)
    assert 0.0 <= score <= 1.0


def test_compare_fingerprints_handles_incompatible_feature_dimensions() -> None:
    first = _sample_fingerprint(sha256="1" * 64)
    narrow = MediaFingerprint(
        format_version=1,
        sha256="2" * 64,
        patterns=np.ones((2, 4), dtype=np.float64),
        colors=np.ones((2, 3), dtype=np.float64) * 100.0,
        contrast=np.ones((2,), dtype=np.float64) * 20.0,
        audio=np.ones((2, 2), dtype=np.float64),
    )

    score = compare_fingerprints(first, narrow)

    assert score == 0.0
