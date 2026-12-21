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
VIDEO_COMPARE_GRID = 8
VIDEO_ZOOM_KEEP = 0.92
VIDEO_ZOOM_WEIGHT = 0.9
TEMPORAL_SCALE_FACTORS = (0.95, 1.0, 1.05)
FLAT_CONTRAST_THRESHOLD = 16.0

AUDIO_SAMPLE_RATE = 8000
AUDIO_WINDOW_SAMPLES = 2000
AUDIO_BAND_COUNT = 64
AUDIO_BAND_WIDTH = 8
AUDIO_SILENCE_PEAK = 0.0

EXHAUSTIVE_MATCH_LIMIT = 256
FFT_TOP_CANDIDATES = 4

MIN_OVERLAP_RATIO = 0.5
VIDEO_WEIGHT = 0.7
AUDIO_WEIGHT = 0.3

FINGERPRINT_FORMAT_VERSION = 1
