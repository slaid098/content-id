"""Constants for media decoding and similarity comparison."""

from __future__ import annotations

TOTAL_TIMEOUT_SECONDS = 270.0

ALLOWED_INPUT_PROTOCOLS = "file"
ALLOWED_INPUT_FORMATS = (
    "mov",
    "matroska",
    "avi",
    "mpegts",
    "mpeg",
    "flv",
    "ogg",
    "m4v",
    "mpegvideo",
    "nut",
    "asf",
    "dv",
    "mxf",
    "rm",
    "swf",
    "gif",
)

VIDEO_FPS = 2
VIDEO_WIDTH = 32
VIDEO_HEIGHT = 32
VIDEO_MAX_SHIFT_FRAMES = 4
FLAT_CONTRAST_THRESHOLD = 16.0

AUDIO_SAMPLE_RATE = 8000
AUDIO_WINDOW_SAMPLES = 2000
AUDIO_BAND_COUNT = 64
AUDIO_BAND_WIDTH = 8
AUDIO_MAX_SHIFT_WINDOWS = 8
AUDIO_SILENCE_PEAK = 0.0

MIN_OVERLAP_RATIO = 0.5
VIDEO_WEIGHT = 0.7
AUDIO_WEIGHT = 0.3
