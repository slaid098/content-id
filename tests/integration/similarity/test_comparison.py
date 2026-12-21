import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import pytest

from content_id.schemas.content_id.similarity import SimilarityScores
from content_id.similarity import compare_video_files, compare_video_scores

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ffmpeg() -> str:
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def _generate(output: Path, arguments: list[str]) -> None:
    subprocess.run(
        [_ffmpeg(), "-y", "-v", "error", *arguments, str(output)],
        check=True,
        capture_output=True,
    )


def _corrupt_audio_track(path: Path) -> None:
    probe = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"Stream #\d+:\d+\[0x([0-9a-f]+)\][^\n]*: Audio:", probe.stderr)
    assert match is not None
    audio_pid = int(match.group(1), 16)
    data = bytearray(path.read_bytes())
    corrupted = 0
    for offset in range(0, len(data) - 187, 188):
        if data[offset] != 0x47:
            continue
        pid = ((data[offset + 1] & 0x1F) << 8) | data[offset + 2]
        if pid != audio_pid:
            continue
        control = (data[offset + 3] >> 4) & 0x03
        payload = offset + 4
        if control in (2, 3):
            payload += 1 + data[offset + 4]
        if control in (1, 3) and payload < offset + 188:
            data[payload : offset + 188] = b"\xff" * (offset + 188 - payload)
            corrupted += 1
    assert corrupted > 0
    path.write_bytes(data)


def _run_cli(
    *args: str,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    paths = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if existing_pythonpath:
        paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "content_id", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("media")
    original = root / "original.mp4"
    identical = root / "identical.mp4"
    reencoded = root / "reencoded.mp4"
    different = root / "different.mp4"
    silent = root / "silent.mp4"
    single_frame = root / "single_frame.mp4"
    broken_audio = root / "broken_audio.ts"
    faststart = root / "faststart.mp4"
    truncated = root / "truncated.mp4"
    flat = root / "flat.mp4"
    flat_copy = root / "flat_copy.mp4"
    flat_single = root / "flat_single.mp4"
    flat_single_copy = root / "flat_single_copy.mp4"
    flat_red = root / "flat_red.mp4"
    flat_blue = root / "flat_blue.mp4"
    flat_black = root / "flat_black.mp4"
    silent_aac = root / "silent_aac.mp4"
    silent_aac_copy = root / "silent_aac_copy.mp4"
    playlist = root / "playlist.m3u8"
    concat_list = root / "concat.ffconcat"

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
        reencoded,
        [
            "-i",
            str(original),
            "-vf",
            "scale=128:96,noise=alls=8:allf=t",
            "-c:v",
            "libx264",
            "-b:v",
            "100k",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
        ],
    )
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
    _generate(
        silent,
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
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
    _generate(
        flat_copy,
        [
            "-i",
            str(flat),
            "-vf",
            "scale=128:96,noise=alls=8:allf=t",
            "-c:v",
            "libx264",
            "-b:v",
            "100k",
            "-pix_fmt",
            "yuv420p",
        ],
    )
    _generate(
        flat_single,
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
        flat_single_copy,
        [
            "-i",
            str(flat_single),
            "-vf",
            "scale=48:48,noise=alls=8:allf=t",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ],
    )
    for color, output in (("red", flat_red), ("blue", flat_blue), ("black", flat_black)):
        _generate(
            output,
            [
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=64x48:d=2:r=10",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ],
        )
    _generate(
        silent_aac,
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ],
    )
    _generate(
        silent_aac_copy,
        [
            "-i",
            str(silent_aac),
            "-vf",
            "scale=128:96,noise=alls=8:allf=t",
            "-c:v",
            "libx264",
            "-b:v",
            "100k",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
        ],
    )
    playlist.write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:10\n"
        "#EXT-X-MEDIA-SEQUENCE:0\n#EXTINF:10,\n"
        "http://127.0.0.1:9/segment.ts\n#EXT-X-ENDLIST\n"
    )
    concat_list.write_text(f"ffconcat version 1.0\nfile '{original}'\n")
    _generate(broken_audio, ["-i", str(original), "-f", "mpegts", "-c", "copy"])
    _corrupt_audio_track(broken_audio)
    _generate(
        faststart,
        ["-i", str(original), "-c", "copy", "-movflags", "+faststart"],
    )
    faststart_bytes = faststart.read_bytes()
    truncated.write_bytes(faststart_bytes[: max(1, len(faststart_bytes) // 2)])
    return {
        "original": original,
        "identical": identical,
        "reencoded": reencoded,
        "different": different,
        "silent": silent,
        "single_frame": single_frame,
        "broken_audio": broken_audio,
        "truncated": truncated,
        "flat": flat,
        "flat_copy": flat_copy,
        "flat_single": flat_single,
        "flat_single_copy": flat_single_copy,
        "flat_red": flat_red,
        "flat_blue": flat_blue,
        "flat_black": flat_black,
        "silent_aac": silent_aac,
        "silent_aac_copy": silent_aac_copy,
        "playlist": playlist,
        "concat_list": concat_list,
    }


def test_identical_bytes_return_exact_one(media: dict[str, Path]) -> None:
    score = compare_video_files(
        media["original"],
        media["identical"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert score == 1.0


def test_reencoded_copy_with_noise_stays_similar(media: dict[str, Path]) -> None:
    first = compare_video_files(
        media["original"],
        media["reencoded"],
        ffmpeg_executable=_ffmpeg(),
    )
    second = compare_video_files(
        media["original"],
        media["reencoded"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert math.isfinite(first)
    assert 0.7 <= first <= 1.0
    assert first == second


def test_different_clips_have_low_similarity(media: dict[str, Path]) -> None:
    score = compare_video_files(
        media["original"],
        media["different"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert math.isfinite(score)
    assert 0.0 <= score <= 0.3


def test_clips_without_audio_are_compared_by_video(media: dict[str, Path]) -> None:
    silent_vs_silent = compare_video_files(
        media["silent"],
        media["silent"],
        ffmpeg_executable=_ffmpeg(),
    )
    original_vs_silent = compare_video_files(
        media["original"],
        media["silent"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert silent_vs_silent == 1.0
    assert math.isfinite(original_vs_silent)
    assert 0.0 <= original_vs_silent <= 1.0


def test_single_frame_video_does_not_break_scoring(media: dict[str, Path]) -> None:
    score = compare_video_files(
        media["single_frame"],
        media["single_frame"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert score == 1.0


@pytest.mark.parametrize(
    ("original_key", "candidate_key"),
    [
        ("flat", "flat_copy"),
        ("flat_single", "flat_single_copy"),
    ],
)
def test_reencoded_flat_color_clip_stays_similar(
    media: dict[str, Path], original_key: str, candidate_key: str
) -> None:
    score = compare_video_files(
        media[original_key],
        media[candidate_key],
        ffmpeg_executable=_ffmpeg(),
    )

    assert math.isfinite(score)
    assert 0.7 <= score <= 1.0


@pytest.mark.parametrize(
    ("first_key", "second_key"),
    [
        ("flat_red", "flat_blue"),
        ("flat_red", "flat_black"),
        ("flat_blue", "flat_black"),
    ],
)
def test_different_flat_colors_have_low_similarity(
    media: dict[str, Path], first_key: str, second_key: str
) -> None:
    score = compare_video_files(
        media[first_key],
        media[second_key],
        ffmpeg_executable=_ffmpeg(),
    )

    assert math.isfinite(score)
    assert 0.0 <= score <= 0.3


def test_reencoded_silent_aac_track_does_not_lower_similarity(
    media: dict[str, Path],
) -> None:
    score = compare_video_files(
        media["silent_aac"],
        media["silent_aac_copy"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert math.isfinite(score)
    assert 0.7 <= score <= 1.0


def test_cli_prints_exact_json_for_identical_video(media: dict[str, Path]) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["identical"]),
        "--json",
    )

    assert result.returncode == 0
    assert result.stderr == ""
    assert len(result.stdout.splitlines()) == 1
    payload = json.loads(result.stdout)
    assert set(payload) == {"schema_version", "available", "checked", "similarity", "reason"}
    assert payload == {
        "schema_version": 1,
        "available": True,
        "checked": True,
        "similarity": 1.0,
        "reason": None,
    }


def test_cli_human_output_contains_real_similarity(media: dict[str, Path]) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["original"]),
    )

    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    assert lines[0] == "content-id: available=true checked=true similarity=1.0 reason=null"


def test_cli_reencoded_copy_is_checked_with_real_score(media: dict[str, Path]) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["reencoded"]),
        "--json",
    )

    assert result.returncode == 0
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload["available"] is True
    assert payload["checked"] is True
    assert payload["reason"] is None
    assert 0.7 <= payload["similarity"] <= 1.0


def test_cli_non_video_file_fails_without_stdout() -> None:
    readme = REPO_ROOT / "README.md"

    result = _run_cli(
        "check",
        "--original",
        str(readme),
        "--candidate",
        str(readme),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert "cannot decode video file" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_truncated_mp4_fails_without_stdout(media: dict[str, Path]) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["truncated"]),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "cannot decode video file" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_broken_audio_stream_fails_without_stdout(media: dict[str, Path]) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["broken_audio"]),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "cannot decode audio file" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("key", ["playlist", "concat_list"])
def test_cli_rejects_playlist_and_concat_inputs(media: dict[str, Path], key: str) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media[key]),
        "--json",
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "cannot decode video file" in result.stderr
    assert "Traceback" not in result.stderr


def test_separate_scores_preserve_identical_video_and_audio(media: dict[str, Path]) -> None:
    scores = compare_video_scores(
        media["original"],
        media["identical"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert scores == SimilarityScores(video=1.0, audio=1.0)


def test_separate_scores_omit_audio_without_signal(media: dict[str, Path]) -> None:
    scores = compare_video_scores(
        media["silent"],
        media["silent"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert scores == SimilarityScores(video=1.0, audio=None)


def test_separate_scores_combine_to_existing_similarity(media: dict[str, Path]) -> None:
    scores = compare_video_scores(
        media["original"],
        media["reencoded"],
        ffmpeg_executable=_ffmpeg(),
    )
    combined = compare_video_files(
        media["original"],
        media["reencoded"],
        ffmpeg_executable=_ffmpeg(),
    )

    assert scores.audio is not None
    assert math.isfinite(scores.video)
    assert math.isfinite(scores.audio)
    assert combined == pytest.approx(0.7 * scores.video + 0.3 * scores.audio)


def test_cli_without_ffmpeg_reports_unavailable(media: dict[str, Path], tmp_path: Path) -> None:
    result = _run_cli(
        "check",
        "--original",
        str(media["original"]),
        "--candidate",
        str(media["original"]),
        "--json",
        extra_env={"IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing-ffmpeg")},
    )

    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout == (
        '{"schema_version":1,"available":false,"checked":false,'
        '"similarity":null,"reason":"ffmpeg_not_available"}\n'
    )
