import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
import pytest

from content_id.exceptions.cli import MediaAnalysisError
from content_id.similarity import compare_video_files

pytestmark = pytest.mark.integration

TRANSFORMED_KEYS = [
    "trim_start",
    "trim_end",
    "partial",
    "speed_095",
    "speed_105",
    "crop",
    "aspect",
    "hflip",
    "overlay",
    "reencoded",
    "fps25",
    "reencoded_fps25",
]


def _ffmpeg() -> str:
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def _generate(output: Path, arguments: list[str]) -> Path:
    subprocess.run(
        [_ffmpeg(), "-y", "-v", "error", *arguments, str(output)],
        check=True,
        capture_output=True,
    )
    return output


def _encode(output: Path, arguments: list[str], *, audio: bool = True) -> Path:
    tail = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        tail += ["-c:a", "aac"]
    return _generate(output, [*arguments, *tail])


def _video_input(pattern: str) -> list[str]:
    return ["-f", "lavfi", "-i", f"{pattern}=duration=20:size=160x120:rate=10"]


def _audio_input(frequency: int) -> list[str]:
    return ["-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=20"]


def _make_original(root: Path) -> Path:
    args = [*_video_input("testsrc"), *_audio_input(440), "-shortest"]
    return _encode(root / "original.mp4", args)


def _make_transformed(root: Path, original: Path) -> dict[str, Path]:
    clips = {
        "trim_start": _encode(root / "trim_start.mp4", ["-ss", "4", "-i", str(original)]),
        "trim_end": _encode(root / "trim_end.mp4", ["-t", "16", "-i", str(original)]),
        "partial": _encode(root / "partial.mp4", ["-ss", "4", "-t", "12", "-i", str(original)]),
        "fps25": _encode(root / "fps25.mp4", ["-i", str(original), "-r", "25"]),
    }
    for name, vf in (
        ("crop", "crop=iw*0.85:ih*0.85,scale=160:120"),
        ("aspect", "scale=160:90"),
        ("hflip", "hflip"),
        ("overlay", "drawbox=x=iw-26:y=ih-20:w=22:h=16:color=white:t=fill"),
        ("reencoded", "scale=128:96,noise=alls=8:allf=t"),
    ):
        clips[name] = _encode(root / f"{name}.mp4", ["-i", str(original), "-vf", vf])
    clips["reencoded_fps25"] = _encode(
        root / "reencoded_fps25.mp4",
        ["-i", str(original), "-vf", "scale=128:96,noise=alls=8:allf=t", "-r", "25"],
    )
    for factor in ("0.95", "1.05"):
        tag = factor.replace(".", "")
        graph = f"[0:v]setpts=PTS/{factor}[v];[0:a]atempo={factor}[a]"
        args = ["-i", str(original), "-filter_complex", graph, "-map", "[v]", "-map", "[a]"]
        clips[f"speed_{tag}"] = _encode(root / f"speed_{tag}.mp4", args)
    clips.update(_make_speed_and_independent(root, original))
    return clips


def _make_speed_and_independent(root: Path, original: Path) -> dict[str, Path]:
    clips = {
        "different": _encode(
            root / "different.mp4",
            [*_video_input("smptebars"), *_audio_input(1000), "-shortest"],
        ),
        "different2": _encode(
            root / "different2.mp4",
            [*_video_input("testsrc2"), *_audio_input(660), "-shortest"],
        ),
    }
    for name, graph, first_map, second_map in (
        ("video_speed_only", "[0:v]setpts=PTS/1.05[v]", "[v]", "0:a"),
        ("audio_speed_only", "[0:a]atempo=1.05[a]", "0:v", "[a]"),
    ):
        args = [
            "-i",
            str(original),
            "-filter_complex",
            graph,
            "-map",
            first_map,
            "-map",
            second_map,
        ]
        clips[name] = _encode(root / f"{name}.mp4", args)
    partials = (
        ("partial_half", "6", "6"),
        ("partial_half_plus", "6.5", "5.5"),
    )
    for name, original_seconds, other_seconds in partials:
        graph = "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]"
        args = ["-ss", "14", "-t", original_seconds, "-i", str(original)]
        args += ["-ss", "0", "-t", other_seconds, "-i", str(clips["different"])]
        args += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]"]
        clips[name] = _encode(root / f"{name}.mp4", args)
    return clips


def _make_silent(root: Path) -> dict[str, Path]:
    silent = _encode(root / "silent_orig.mp4", _video_input("testsrc"), audio=False)
    transform = ["-vf", "hflip,crop=iw*0.85:ih*0.85,scale=160:120"]
    silent_transformed = _encode(
        root / "silent_transformed.mp4",
        ["-i", str(silent), *transform],
        audio=False,
    )
    silent_aac = _encode(
        root / "silent_aac.mp4",
        [*_video_input("testsrc"), "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "20"],
    )
    silent_aac_transformed = _encode(
        root / "silent_aac_transformed.mp4",
        ["-i", str(silent_aac), *transform],
    )
    return {
        "silent_orig": silent,
        "silent_transformed": silent_transformed,
        "silent_aac": silent_aac,
        "silent_aac_transformed": silent_aac_transformed,
    }


def _make_truncated(root: Path, original: Path) -> Path:
    faststart = _generate(
        root / "faststart.mp4", ["-i", str(original), "-c", "copy", "-movflags", "+faststart"]
    )
    data = faststart.read_bytes()
    truncated = root / "truncated.mp4"
    truncated.write_bytes(data[: max(1, len(data) // 2)])
    return truncated


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("robustness")
    original = _make_original(root)
    identical = root / "identical.mp4"
    identical.write_bytes(original.read_bytes())
    return {
        "original": original,
        "identical": identical,
        "truncated": _make_truncated(root, original),
        **_make_transformed(root, original),
        **_make_silent(root),
    }


def _compare(media: dict[str, Path], first_key: str, second_key: str) -> float:
    return compare_video_files(media[first_key], media[second_key], ffmpeg_executable=_ffmpeg())


@pytest.mark.parametrize("key", TRANSFORMED_KEYS)
def test_transformed_copy_stays_similar(media: dict[str, Path], key: str) -> None:
    score = _compare(media, "original", key)

    assert math.isfinite(score)
    assert 0.7 <= score <= 1.0


@pytest.mark.parametrize("key", ["different", "different2"])
def test_independent_clips_have_low_similarity(media: dict[str, Path], key: str) -> None:
    score = _compare(media, "original", key)

    assert math.isfinite(score)
    assert 0.0 <= score <= 0.3


@pytest.mark.parametrize("key", ["partial_half", "partial_half_plus"])
def test_partial_fragment_at_overlap_threshold_matches(media: dict[str, Path], key: str) -> None:
    assert _compare(media, "original", key) >= 0.7


@pytest.mark.parametrize("key", ["video_speed_only", "audio_speed_only"])
def test_speed_change_on_single_stream_stays_similar(media: dict[str, Path], key: str) -> None:
    score = _compare(media, "original", key)

    assert math.isfinite(score)
    assert 0.7 <= score <= 1.0


def test_identical_file_returns_one_and_repeated_runs_are_deterministic(
    media: dict[str, Path],
) -> None:
    assert _compare(media, "original", "identical") == 1.0
    first = _compare(media, "original", "hflip")
    second = _compare(media, "original", "hflip")
    assert first == second
    assert 0.7 <= first <= 1.0


def test_silent_and_missing_audio_transforms_stay_similar(media: dict[str, Path]) -> None:
    assert 0.7 <= _compare(media, "silent_orig", "silent_transformed") <= 1.0
    assert 0.7 <= _compare(media, "silent_aac", "silent_aac_transformed") <= 1.0
    assert 0.7 <= _compare(media, "original", "silent_orig") <= 1.0


def test_truncated_identical_file_raises_decode_error(media: dict[str, Path]) -> None:
    with pytest.raises(MediaAnalysisError, match="cannot decode"):
        _compare(media, "truncated", "truncated")
