"""Unit tests for structured judge verdict evaluation."""

from __future__ import annotations

import math

import pytest

from content_id.constants.judge import (
    AUDIO_FINGERPRINT_MATCH_CODE,
    FAILURE_CODES,
    JUDGE_SCHEMA_VERSION,
    JUDGE_VERSION,
    VIDEO_FINGERPRINT_MATCH_CODE,
)
from content_id.judge import unavailable_verdict
from content_id.judge.service import evaluate_verdict
from content_id.schemas.content_id.similarity import SimilarityScores

VIDEO_FAILURE = {
    "code": "video_fingerprint_match",
    "message": "video fingerprint matched reference",
}
AUDIO_FAILURE = {
    "code": "audio_fingerprint_match",
    "message": "audio fingerprint matched reference",
}
VERDICT_KEYS = {
    "schema_version",
    "judge_version",
    "available",
    "checked",
    "passed",
    "failures",
    "reason",
}


def test_both_scores_at_threshold_produce_ordered_failures() -> None:
    verdict = evaluate_verdict(SimilarityScores(video=0.5, audio=0.5))

    assert verdict == {
        "schema_version": 1,
        "judge_version": "2026-12-21.1",
        "available": True,
        "checked": True,
        "passed": False,
        "failures": [VIDEO_FAILURE, AUDIO_FAILURE],
        "reason": None,
    }
    assert set(verdict) == VERDICT_KEYS
    assert [failure["code"] for failure in verdict["failures"]] == [
        VIDEO_FINGERPRINT_MATCH_CODE,
        AUDIO_FINGERPRINT_MATCH_CODE,
    ]
    assert len({failure["code"] for failure in verdict["failures"]}) == 2


def test_scores_below_threshold_pass_without_failures() -> None:
    verdict = evaluate_verdict(SimilarityScores(video=0.499, audio=0.499))

    assert verdict["passed"] is True
    assert verdict["failures"] == []
    assert verdict["reason"] is None


def test_video_threshold_is_inclusive_and_audio_is_optional() -> None:
    matched = evaluate_verdict(SimilarityScores(video=0.5, audio=None))
    unmatched = evaluate_verdict(SimilarityScores(video=0.4999, audio=None))

    assert matched["passed"] is False
    assert matched["failures"] == [VIDEO_FAILURE]
    assert unmatched["passed"] is True
    assert unmatched["failures"] == []


def test_audio_only_match_reports_single_audio_failure() -> None:
    verdict = evaluate_verdict(SimilarityScores(video=0.1, audio=0.9))

    assert verdict["passed"] is False
    assert verdict["failures"] == [AUDIO_FAILURE]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_scores_never_match(value: float) -> None:
    video_non_finite = evaluate_verdict(SimilarityScores(video=value, audio=None))
    audio_non_finite = evaluate_verdict(SimilarityScores(video=0.0, audio=value))

    assert video_non_finite["passed"] is True
    assert video_non_finite["failures"] == []
    assert audio_non_finite["passed"] is True
    assert audio_non_finite["failures"] == []


def test_verdict_does_not_expose_scores_or_thresholds() -> None:
    verdict = evaluate_verdict(SimilarityScores(video=0.9, audio=0.9))

    assert set(verdict) == VERDICT_KEYS
    assert "similarity" not in verdict
    assert "score" not in verdict
    for failure in verdict["failures"]:
        assert set(failure) == {"code", "message"}
        assert failure["message"]
        assert not any(character.isdigit() for character in failure["message"])


def test_verdict_version_codes_and_determinism() -> None:
    scores = SimilarityScores(video=0.8, audio=0.2)
    first = evaluate_verdict(scores)
    second = evaluate_verdict(scores)

    assert first == second
    assert first["schema_version"] == JUDGE_SCHEMA_VERSION
    assert first["judge_version"] == JUDGE_VERSION
    assert first["judge_version"] == "2026-12-21.1"
    assert FAILURE_CODES == (VIDEO_FINGERPRINT_MATCH_CODE, AUDIO_FINGERPRINT_MATCH_CODE)


def test_unavailable_verdict_has_null_passed_and_reason() -> None:
    verdict = unavailable_verdict()

    assert verdict == {
        "schema_version": 1,
        "judge_version": "2026-12-21.1",
        "available": False,
        "checked": False,
        "passed": None,
        "failures": [],
        "reason": "ffmpeg_not_available",
    }
    assert verdict["passed"] is not True
    assert verdict["passed"] is not False
    assert set(verdict) == VERDICT_KEYS
