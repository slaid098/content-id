"""Constants for the structured Content ID judge verdict."""

from __future__ import annotations

JUDGE_SCHEMA_VERSION = 1
JUDGE_VERSION = "2026-12-21.1"

VIDEO_MATCH_THRESHOLD = 0.5
AUDIO_MATCH_THRESHOLD = 0.5

VIDEO_FINGERPRINT_MATCH_CODE = "video_fingerprint_match"
AUDIO_FINGERPRINT_MATCH_CODE = "audio_fingerprint_match"

FAILURE_MESSAGES: dict[str, str] = {
    VIDEO_FINGERPRINT_MATCH_CODE: "video fingerprint matched reference",
    AUDIO_FINGERPRINT_MATCH_CODE: "audio fingerprint matched reference",
}
FAILURE_CODES: tuple[str, ...] = tuple(FAILURE_MESSAGES)
