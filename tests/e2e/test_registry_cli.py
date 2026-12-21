"""End-to-end contract tests for the content-id registry CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

UNAVAILABLE_MATCH_JSON = (
    '{"schema_version":1,"available":false,"checked":false,"matches":[],'
    '"reason":"ffmpeg_not_available"}'
)
UNAVAILABLE_MATCH_HUMAN = (
    "content-id: available=false checked=false matches=0 top=- reason=ffmpeg_not_available"
)


def _index(
    run_cli,
    entrypoint,
    db_path: Path,
    record_id: str,
    file_path: Path,
):
    result = run_cli(
        entrypoint,
        "index",
        "add",
        "--db",
        str(db_path),
        "--id",
        record_id,
        "--file",
        str(file_path),
    )
    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout == f"content-id: indexed id={record_id}\n"


def test_index_add_and_match_identical_prints_exact_json_and_human(
    entrypoint, e2e_media, run_cli, parse_human, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    matched = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--json",
    )
    assert matched.returncode == 0
    assert matched.stderr == ""
    assert matched.stdout == (
        '{"schema_version":1,"available":true,"checked":true,"matches":'
        '[{"id":"orig","similarity":1.0}],"reason":null}\n'
    )

    human = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--top",
        "10",
    )
    assert parse_human(human) == (
        "content-id: available=true checked=true matches=1 top=orig:1.0 reason=null"
    )


def test_match_accepts_top_above_sqlite_integer_limit(
    entrypoint, e2e_media, run_cli, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    result = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--top",
        str(10**20),
        "--json",
    )

    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout == (
        '{"schema_version":1,"available":true,"checked":true,"matches":'
        '[{"id":"orig","similarity":1.0}],"reason":null}\n'
    )


def test_duplicate_digests_are_both_returned_sorted_by_id(
    entrypoint, e2e_media, run_cli, parse_human, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "z-clip", e2e_media["original"])
    _index(run_cli, entrypoint, db_path, "a-clip", e2e_media["original"])

    matched = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--json",
    )

    assert matched.returncode == 0
    assert matched.stderr == ""
    assert matched.stdout == (
        '{"schema_version":1,"available":true,"checked":true,"matches":'
        '[{"id":"a-clip","similarity":1.0},{"id":"z-clip","similarity":1.0}],'
        '"reason":null}\n'
    )
    human = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--top",
        "1",
    )
    assert parse_human(human) == (
        "content-id: available=true checked=true matches=1 top=a-clip:1.0 reason=null"
    )


def test_transformed_and_independent_clips_match_expected_scores(
    entrypoint, e2e_media, run_cli, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    reencoded = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["reencoded"]),
        "--json",
    )
    assert reencoded.returncode == 0
    assert reencoded.stderr == ""
    assert '"id":"orig"' in reencoded.stdout
    score = float(reencoded.stdout.split('"similarity":')[1].split("}")[0])
    assert 0.7 <= score <= 1.0

    independent = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["different"]),
        "--json",
    )
    assert independent.returncode == 0
    assert independent.stderr == ""
    independent_score = float(independent.stdout.split('"similarity":')[1].split("}")[0])
    assert 0.0 <= independent_score <= 0.3


def test_silent_candidate_matches_original_and_remove_is_idempotent(
    entrypoint, e2e_media, run_cli, parse_human, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    matched = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["silent"]),
        "--json",
    )
    assert matched.returncode == 0
    assert '"id":"orig"' in matched.stdout
    score = float(matched.stdout.split('"similarity":')[1].split("}")[0])
    assert 0.7 <= score <= 1.0

    for _ in range(2):
        removed = run_cli(entrypoint, "index", "remove", "--db", str(db_path), "--id", "orig")
        assert removed.returncode == 0
        assert removed.stderr == ""
        assert removed.stdout == "content-id: removed id=orig\n"

    empty = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
        "--json",
    )
    assert empty.returncode == 0
    assert empty.stderr == ""
    assert empty.stdout == (
        '{"schema_version":1,"available":true,"checked":true,"matches":[],"reason":null}\n'
    )
    empty_human = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["identical"]),
    )
    assert parse_human(empty_human) == (
        "content-id: available=true checked=true matches=0 top=- reason=null"
    )


def test_missing_ffmpeg_prints_exact_unavailable_match_contract(
    entrypoint, e2e_media, run_cli, parse_human, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])
    missing = str(tmp_path / "missing-ffmpeg")

    json_result = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["original"]),
        "--json",
        extra_env={"IMAGEIO_FFMPEG_EXE": missing},
    )
    assert json_result.returncode == 0
    assert json_result.stderr == ""
    assert json_result.stdout == UNAVAILABLE_MATCH_JSON + "\n"

    human_result = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media["original"]),
        extra_env={"IMAGEIO_FFMPEG_EXE": missing},
    )
    assert parse_human(human_result) == UNAVAILABLE_MATCH_HUMAN


@pytest.mark.parametrize("broken_key", ["text", "random_bytes", "empty", "truncated"])
def test_broken_candidate_and_index_add_fail_without_corrupting_database(
    entrypoint, e2e_media, run_cli, assert_error, tmp_path: Path, broken_key: str
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    match_result = run_cli(
        entrypoint,
        "match",
        "--db",
        str(db_path),
        "--file",
        str(e2e_media[broken_key]),
        "--json",
    )
    assert_error(match_result, returncode=1, message="content-id: error:")

    add_result = run_cli(
        entrypoint,
        "index",
        "add",
        "--db",
        str(db_path),
        "--id",
        "broken",
        "--file",
        str(e2e_media[broken_key]),
    )
    assert_error(add_result, returncode=1, message="content-id: error:")


def test_index_remove_missing_id_and_argument_errors(
    entrypoint, e2e_media, run_cli, assert_error, tmp_path: Path
) -> None:
    db_path = tmp_path / "registry.db"
    _index(run_cli, entrypoint, db_path, "orig", e2e_media["original"])

    missing = run_cli(entrypoint, "index", "remove", "--db", str(db_path), "--id", "absent")
    assert missing.returncode == 0
    assert missing.stderr == ""
    assert missing.stdout == "content-id: removed id=absent\n"

    missing_db = run_cli(
        entrypoint,
        "index",
        "remove",
        "--db",
        str(tmp_path / "missing.db"),
        "--id",
        "orig",
    )
    assert_error(missing_db, returncode=2, message="content-id: error:")

    empty_id = run_cli(
        entrypoint,
        "index",
        "add",
        "--db",
        str(db_path),
        "--id",
        "   ",
        "--file",
        str(e2e_media["original"]),
    )
    assert_error(empty_id, returncode=2, message="id must not be empty")

    missing_parent = run_cli(
        entrypoint,
        "index",
        "add",
        "--db",
        str(tmp_path / "missing-dir" / "registry.db"),
        "--id",
        "orig",
        "--file",
        str(e2e_media["original"]),
    )
    assert_error(missing_parent, returncode=2, message="parent directory")

    for bad_top in ("0", "-1", "abc"):
        bad_match = run_cli(
            entrypoint,
            "match",
            "--db",
            str(db_path),
            "--file",
            str(e2e_media["original"]),
            "--top",
            bad_top,
            "--json",
        )
        assert_error(bad_match, returncode=2, message="--top must be a positive integer")


def test_broken_database_and_missing_paths_are_argument_errors(
    entrypoint, e2e_media, run_cli, assert_error, tmp_path: Path
) -> None:
    broken_db = tmp_path / "broken.db"
    broken_db.write_text("this is not sqlite")
    match_broken = run_cli(
        entrypoint,
        "match",
        "--db",
        str(broken_db),
        "--file",
        str(e2e_media["original"]),
        "--json",
    )
    assert_error(match_broken, returncode=2, message="content-id: error:")

    remove_broken = run_cli(entrypoint, "index", "remove", "--db", str(broken_db), "--id", "orig")
    assert_error(remove_broken, returncode=2, message="content-id: error:")

    missing_candidate = run_cli(
        entrypoint,
        "match",
        "--db",
        str(broken_db),
        "--file",
        str(tmp_path / "missing.mp4"),
        "--json",
    )
    assert_error(
        missing_candidate,
        returncode=2,
        message="candidate path does not exist",
    )
