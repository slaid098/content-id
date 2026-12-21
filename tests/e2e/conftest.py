"""Shared fixtures and helpers for end-to-end CLI tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import imageio_ffmpeg
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

CLI_TIMEOUT_SECONDS = 120.0
FFMPEG_TIMEOUT_SECONDS = 240.0
SOURCE_SECONDS = 20

ENTRYPOINTS = ("console", "module")
CHECK_KEYS = {"schema_version", "available", "checked", "similarity", "reason"}
JUDGE_KEYS = {
    "schema_version",
    "judge_version",
    "available",
    "checked",
    "passed",
    "failures",
    "reason",
}

Entrypoint = Literal["console", "module"]


def resolve_cli_command(entrypoint: Entrypoint) -> list[str]:
    """Return the argv prefix for a public CLI entry point.

    Raises:
        AssertionError: The installed console script is missing.
    """
    if entrypoint == "console":
        found = shutil.which("content-id")
        if found:
            return [found]
        candidate = Path(sys.executable).parent / "content-id"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]
        raise AssertionError(
            "content-id console script is not installed; run `uv sync --all-groups`"
        )
    if entrypoint == "module":
        return [sys.executable, "-m", "content_id"]
    raise AssertionError(f"unknown CLI entry point: {entrypoint}")


def run_cli_process(
    entrypoint: Entrypoint,
    *args: str,
    extra_env: dict[str, str] | None = None,
    timeout: float = CLI_TIMEOUT_SECONDS,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the CLI as a subprocess with a finite timeout and isolated environment."""
    command = resolve_cli_command(entrypoint)
    env = os.environ.copy()
    env.pop("IMAGEIO_FFMPEG_EXE", None)
    if extra_env:
        env.update(extra_env)
    try:
        return subprocess.run(
            [*command, *args],
            cwd=cwd or REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError(f"CLI command timed out after {timeout}s: {command}") from error


def ffmpeg_executable() -> str:
    """Return the bundled imageio-ffmpeg binary path."""
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def run_ffmpeg(
    arguments: Sequence[str],
    *,
    timeout: float = FFMPEG_TIMEOUT_SECONDS,
) -> None:
    """Run the bundled ffmpeg with captured output and a finite timeout."""
    try:
        result = subprocess.run(
            [ffmpeg_executable(), "-y", "-v", "error", *arguments],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError(f"ffmpeg timed out after {timeout}s") from error
    if result.returncode != 0:
        raise AssertionError(f"ffmpeg failed with code {result.returncode}: {result.stderr}")


def make_clip(output: Path, arguments: Sequence[str]) -> None:
    """Generate a media file at the given path with ffmpeg arguments."""
    run_ffmpeg([*arguments, str(output)])


def _generate_source_clips(original: Path, different: Path) -> None:
    duration = SOURCE_SECONDS
    make_clip(
        original,
        [
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ],
    )
    make_clip(
        different,
        [
            "-f",
            "lavfi",
            "-i",
            f"smptebars=duration={duration}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=1000:duration={duration}",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ],
    )


def _generate_derived_clips(original: Path, reencoded: Path, silent: Path) -> None:
    transform = "scale=128:96,noise=alls=8:allf=t"
    make_clip(
        reencoded,
        [
            "-i",
            str(original),
            "-vf",
            transform,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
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
    make_clip(
        silent,
        [
            "-i",
            str(original),
            "-an",
            "-vf",
            transform,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-b:v",
            "100k",
            "-pix_fmt",
            "yuv420p",
        ],
    )


def _generate_broken_inputs(root: Path, original: Path) -> dict[str, Path]:
    faststart = root / "faststart.mp4"
    make_clip(faststart, ["-i", str(original), "-c", "copy", "-movflags", "+faststart"])
    faststart_bytes = faststart.read_bytes()
    truncated = root / "truncated.mp4"
    truncated.write_bytes(faststart_bytes[: max(1, len(faststart_bytes) // 2)])

    text = root / "text.txt"
    text.write_text("this is not a video file\n")
    random_bytes = root / "random_bytes.mp4"
    random_bytes.write_bytes(bytes(range(256)) * 64)
    empty = root / "empty.mp4"
    empty.write_bytes(b"")
    return {
        "truncated": truncated,
        "text": text,
        "random_bytes": random_bytes,
        "empty": empty,
    }


def generate_media(root: Path) -> dict[str, Path]:
    """Generate the shared synthetic clips and broken inputs once per session."""
    original = root / "original.mp4"
    identical = root / "identical.mp4"
    reencoded = root / "reencoded.mp4"
    different = root / "different.mp4"
    silent = root / "silent.mp4"

    _generate_source_clips(original, different)
    identical.write_bytes(original.read_bytes())
    _generate_derived_clips(original, reencoded, silent)
    media = {
        "original": original,
        "identical": identical,
        "reencoded": reencoded,
        "different": different,
        "silent": silent,
    }
    media.update(_generate_broken_inputs(root, original))
    return media


def _generate_judge_clips(root: Path, original: Path, different: Path) -> dict[str, Path]:
    video_only = root / "video_only.mp4"
    audio_only = root / "audio_only.mp4"
    silent_track = root / "silent_track.mp4"
    make_clip(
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
    make_clip(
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
    make_clip(
        silent_track,
        [
            "-i",
            str(original),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            str(SOURCE_SECONDS),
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
    return {
        "video_only": video_only,
        "audio_only": audio_only,
        "silent_track": silent_track,
    }


def parse_json_result(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Assert the successful compact JSON contract and return the payload."""
    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    assert result.stdout == f"{lines[0]}\n"
    payload = json.loads(lines[0])
    assert isinstance(payload, dict)
    assert set(payload) == CHECK_KEYS
    assert lines[0] == json.dumps(payload, separators=(",", ":"))
    return payload


def parse_judge_json_result(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Assert the successful compact judge JSON contract and return the payload."""
    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    assert result.stdout == f"{lines[0]}\n"
    payload = json.loads(lines[0])
    assert isinstance(payload, dict)
    assert set(payload) == JUDGE_KEYS
    assert lines[0] == json.dumps(payload, separators=(",", ":"))
    return payload


def parse_human_result(result: subprocess.CompletedProcess[str]) -> str:
    """Assert a successful single-line human response and return the line."""
    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 1
    assert result.stdout == f"{lines[0]}\n"
    return lines[0]


def assert_cli_error(
    result: subprocess.CompletedProcess[str],
    *,
    returncode: int,
    message: str = "",
    prefix: str = "content-id: error:",
) -> None:
    """Assert the CLI error contract: exact code, empty stdout, clean stderr."""
    assert result.returncode == returncode
    assert result.stdout == ""
    assert prefix in result.stderr
    assert "Traceback" not in result.stderr
    if message:
        assert message in result.stderr


@pytest.fixture(scope="session")
def e2e_media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Provide the shared 20-second synthetic media set."""
    return generate_media(tmp_path_factory.mktemp("e2e-media"))


@pytest.fixture(scope="session")
def judge_media(
    e2e_media: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """Provide the shared media set plus judge-specific derived clips."""
    media = dict(e2e_media)
    media.update(
        _generate_judge_clips(
            tmp_path_factory.mktemp("e2e-judge-media"),
            e2e_media["original"],
            e2e_media["different"],
        )
    )
    return media


@pytest.fixture(params=ENTRYPOINTS)
def entrypoint(request: pytest.FixtureRequest) -> Entrypoint:
    """Run each test against the console script and module entry points."""
    return cast(Entrypoint, request.param)


@pytest.fixture
def run_cli() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Expose the CLI subprocess runner."""
    return run_cli_process


@pytest.fixture
def parse_json() -> Callable[[subprocess.CompletedProcess[str]], dict[str, Any]]:
    """Expose the compact JSON result parser."""
    return parse_json_result


@pytest.fixture
def parse_judge_json() -> Callable[[subprocess.CompletedProcess[str]], dict[str, Any]]:
    """Expose the compact judge JSON result parser."""
    return parse_judge_json_result


@pytest.fixture
def parse_human() -> Callable[[subprocess.CompletedProcess[str]], str]:
    """Expose the human-readable result parser."""
    return parse_human_result


@pytest.fixture
def assert_error() -> Callable[..., None]:
    """Expose the CLI error contract assertion."""
    return assert_cli_error
