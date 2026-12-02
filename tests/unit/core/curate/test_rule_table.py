"""Tests for the curate reconciliation algorithm."""

from typing import Any

import pytest

from lightspeed_evaluation.core.curate.rule_table import classify, eval_from_results
from lightspeed_evaluation.core.ingestion.config import OverrideSpec


def _sig(polarity: str, value: str = "v", type_: str = "t") -> dict[str, Any]:
    """Build an enriched signal (as written at ingest time)."""
    return {"value": value, "polarity": polarity, "type": type_}


def test_pass_with_agreeing_signal_is_positive() -> None:
    """Eval pass + a positive signal -> positive, 1 agreeing / 0 disagreeing."""
    label = classify("pass", {"uf": _sig("positive")})
    assert label.bucket == "positive"
    assert (label.agreeing, label.disagreeing) == (1, 0)
    assert label.needs_review is False


def test_fail_with_agreeing_signal_is_negative() -> None:
    """Eval fail + a negative signal -> negative, 1 agreeing."""
    label = classify("fail", {"er": _sig("negative")})
    assert label.bucket == "negative"
    assert (label.agreeing, label.disagreeing) == (1, 0)


def test_disagreeing_signal_is_edge_needing_review() -> None:
    """A signal contradicting the eval result -> edge, review."""
    label = classify("pass", {"uf": _sig("negative")})
    assert label.bucket == "edge"
    assert label.needs_review is True


def test_no_signals_is_unconfirmed() -> None:
    """Eval result with no interpretable signal -> unconfirmed (pass or fail)."""
    assert classify("pass", {}).bucket == "unconfirmed"
    assert classify("fail", {}).bucket == "unconfirmed"


def test_neutral_signals_are_ignored() -> None:
    """Neutral polarity does not count as a vote."""
    assert classify("pass", {"a": _sig("neutral")}).bucket == "unconfirmed"


def test_agreeing_signals_are_counted() -> None:
    """Multiple agreeing signals raise the agreeing count (corroboration)."""
    signals = {"uf": _sig("positive"), "er": _sig("positive")}
    label = classify("pass", signals)
    assert label.bucket == "positive"
    assert (label.agreeing, label.disagreeing) == (2, 0)


def test_edge_counts_agree_and_disagree() -> None:
    """An edge reports how many signals agree vs disagree with the eval."""
    # eval fail -> negative agrees, positive disagrees.
    signals = {"er": _sig("negative"), "uf": _sig("positive")}
    label = classify("fail", signals)
    assert label.bucket == "edge"
    assert (label.agreeing, label.disagreeing) == (1, 1)


def test_raw_scalar_signal_is_ignored() -> None:
    """A non-enriched (scalar) signal cannot be interpreted -> ignored."""
    assert classify("pass", {"er": "resolved"}).bucket == "unconfirmed"


def test_override_matches_and_wins() -> None:
    """A matching override replaces the computed label."""
    overrides = [
        OverrideSpec(
            match={"eval": "fail", "er": "resolved"},
            bucket="edge",
            review=True,
            note="resolved may be premature",
        )
    ]
    signals = {"er": _sig("positive", value="resolved")}
    label = classify("fail", signals, overrides)
    assert label.bucket == "edge"
    assert label.needs_review is True
    assert label.note == "resolved may be premature"


def test_override_only_applies_on_full_match() -> None:
    """An override whose match does not fully apply is ignored."""
    overrides = [OverrideSpec(match={"eval": "pass", "er": "resolved"}, bucket="edge")]
    signals = {"er": _sig("positive", value="resolved")}
    # eval is fail, override requires pass -> no match -> algorithm result.
    label = classify("fail", signals, overrides)
    assert label.bucket == "edge"  # fail + positive = disagreement = edge anyway
    # confirm via a non-conflicting case:
    label2 = classify("pass", {"er": _sig("positive", value="other")}, overrides)
    assert label2.bucket == "positive"  # value 'other' != 'resolved' -> no override


def test_override_can_pin_bucket_and_review() -> None:
    """An override may pin the bucket and review flag."""
    overrides = [OverrideSpec(match={"eval": "pass"}, bucket="edge", review=True)]
    label = classify("pass", {"uf": _sig("positive")}, overrides)
    assert label.bucket == "edge"
    assert label.needs_review is True


@pytest.mark.parametrize(
    "statuses,expected",
    [
        (["PASS"], "pass"),
        (["PASS", "FAIL"], "fail"),
        (["FAIL"], "fail"),
        (["ERROR", "SKIPPED"], None),
        ([], None),
    ],
)
def test_eval_from_results(statuses: list[str], expected: object) -> None:
    """Per-metric statuses aggregate to fail/pass/None."""
    assert eval_from_results(statuses) == expected
