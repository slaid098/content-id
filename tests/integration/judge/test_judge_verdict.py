"""Integration tests for the structured judge on synthetic media clips."""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import pytest

from content_id.exceptions.cli import MediaAnalysisError
from content_id.judge import judge_video_files

pytestmark = pytest.mark.integration

VIDEO_FAILURE = {
    "code": "video_fingerprint_match",
    "message": "video fingerprint matched reference",
}
AUDIO_FAILURE = {
    "code": "audio_fingerprint_match",
    "message": "audio fingerprint matched reference",
}


def _ffmpeg() -> str:
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def _generate(output: Path, arguments: list[str]) -> None:
    subprocess.run(
        [_ffmpeg(), "-y", "-v", "error", *arguments, str(output)],
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="module")
def judge_media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("judge-media")
    original = root / "original.mp4"
    identical = root / "identical.mp4"
    different = root / "different.mp4"
    silent_video = root / "silent_video.mp4"
    video_only = root / "video_only.mp4"
    audio_only = root / "audio_only.mp4"
    silent_track = root / "silent_track.mp4"
    single_frame = root / "single_frame.mp4"
    flat = root / "flat.mp4"
    text = root / "text.txt"

    _generate(
        original,
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ],
    )
    identical.write_bytes(original.read_bytes())
    _generate(
        different,
        [
            "-f",
            "lavfi",
            "-i",
            "smptebars=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=2",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ],
    )
    _generate(silent_video, ["-i", str(original), "-an", "-c:v", "copy"])
    _generate(
        video_only,
        [
            "-i",
            str(original),
            "-i",
            str(different),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
        ],
    )
    _generate(
        audio_only,
        [
            "-i",
            str(different),
            "-i",
            str(original),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
        ],
    )
    _generate(
        silent_track,
        [
            "-i",
            str(original),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "2",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
        ],
    )
    _generate(
        single_frame,
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=0.04:r=25",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ],
    )
    _generate(
        flat,
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=160x120:d=2:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ],
    )
    text.write_text("this is not a video file\n")
    return {
        "original": original,
        "identical": identical,
        "different": different,
        "silent_video": silent_video,
        "video_only": video_only,
        "audio_only": audio_only,
        "silent_track": silent_track,
        "single_frame": single_frame,
        "flat": flat,
        "text": text,
    }


def test_identical_clip_with_audio_reports_both_codes(judge_media: dict[str, Path]) -> None:
    verdict = judge_video_files(
        judge_media["original"],
        judge_media["identical"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert verdict["available"] is True
    assert verdict["checked"] is True
    assert verdict["passed"] is False
    assert verdict["failures"] == [VIDEO_FAILURE, AUDIO_FAILURE]
    assert verdict["reason"] is None


def test_independent_clips_pass_without_failures(judge_media: dict[str, Path]) -> None:
    verdict = judge_video_files(
        judge_media["original"],
        judge_media["different"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert verdict["passed"] is True
    assert verdict["failures"] == []
    assert verdict["reason"] is None


@pytest.mark.parametrize("candidate_key", ["silent_video", "video_only", "silent_track"])
def test_video_match_without_comparable_audio_reports_only_video(
    judge_media: dict[str, Path], candidate_key: str
) -> None:
    verdict = judge_video_files(
        judge_media["original"],
        judge_media[candidate_key],
        ffmpeg_executable=_ffmpeg(),
    )

    assert verdict["passed"] is False
    assert verdict["failures"] == [VIDEO_FAILURE]


def test_audio_match_with_different_video_reports_only_audio(
    judge_media: dict[str, Path],
) -> None:
    verdict = judge_video_files(
        judge_media["original"],
        judge_media["audio_only"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert verdict["passed"] is False
    assert verdict["failures"] == [AUDIO_FAILURE]


def test_identical_broken_file_raises_decode_error(judge_media: dict[str, Path]) -> None:
    with pytest.raises(MediaAnalysisError, match="cannot decode video file"):
        judge_video_files(
            judge_media["text"],
            judge_media["text"],
            ffmpeg_executable=_ffmpeg(),
        )


@pytest.mark.parametrize("key", ["single_frame", "flat"])
def test_short_and_flat_identical_clips_are_deterministic(
    judge_media: dict[str, Path], key: str
) -> None:
    first = judge_video_files(
        judge_media[key],
        judge_media[key],
        ffmpeg_executable=_ffmpeg(),
    )
    second = judge_video_files(
        judge_media[key],
        judge_media[key],
        ffmpeg_executable=_ffmpeg(),
    )

    assert first == second
    assert first["passed"] is False
    assert first["failures"] == [VIDEO_FAILURE]
