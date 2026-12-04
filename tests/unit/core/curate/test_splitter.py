"""Tests for the curate splitter."""

import json
from pathlib import Path

import pytest
import yaml

from lightspeed_evaluation.core.curate.splitter import _signal_label, curate


def test_signal_label_appends_type_when_present() -> None:
    """A signal's type rides along with its value for the review queue."""
    assert _signal_label(
        "exit_reason", {"value": "escalated", "type": "deterministic"}
    ) == ("exit_reason=escalated [deterministic]")


def test_signal_label_omits_absent_type() -> None:
    """A signal without a type renders as a bare name=value."""
    assert _signal_label("uf", {"value": "positive"}) == "uf=positive"


def _write_eval_data(path: Path, conversations: list, as_dict: bool = False) -> None:
    payload = (
        {"metadata": {"description": "x"}, "conversations": conversations}
        if as_dict
        else conversations
    )
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, sort_keys=False)


def _write_results(path: Path, results: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f)


def _es(polarity: str, value: str = "v") -> dict:
    """An enriched signal as written at ingest time."""
    return {"value": value, "polarity": polarity, "type": "t"}


def _base_conversations() -> list:
    return [
        {
            "conversation_group_id": "c1",
            "turns": [
                {
                    "turn_id": "t1",  # pass + positive signals -> positive
                    "query": "q1",
                    "signals": {
                        "user_feedback": _es("positive", "positive"),
                        "exit_reason": _es("positive", "resolved"),
                    },
                },
                {
                    "turn_id": "t2",  # fail + positive -> edge (review)
                    "query": "q2",
                    "signals": {"user_feedback": _es("positive", "positive")},
                },
                {
                    "turn_id": "t3",  # pass + no signals -> unconfirmed
                    "query": "q3",
                },
            ],
        }
    ]


def _results() -> list:
    return [
        {"conversation_group_id": "c1", "turn_id": "t1", "result": "PASS"},
        {"conversation_group_id": "c1", "turn_id": "t2", "result": "FAIL"},
        {"conversation_group_id": "c1", "turn_id": "t3", "result": "PASS"},
    ]


def _results_with_signals() -> list:
    """Results rows carrying per-turn signals (signal-carrying eval run)."""
    return [
        {
            "conversation_group_id": "c1",
            "turn_id": "t1",
            "result": "PASS",
            "query": "q1",
            "response": "r1",
            "signals": {
                "user_feedback": _es("positive", "positive"),
                "exit_reason": _es("positive", "resolved"),
            },
        },
        {
            "conversation_group_id": "c1",
            "turn_id": "t2",
            "result": "FAIL",
            "query": "q2",
            "response": "r2",
            "signals": {
                "user_feedback": _es("negative", "negative"),
                "exit_reason": _es("negative", "escalated"),
            },
        },
    ]


def test_curate_single_file_from_results_signals(tmp_path: Path) -> None:
    """With signals on the results, curate needs no eval-data file."""
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    _write_results(results, _results_with_signals())

    report = curate(str(results), None, str(out))

    assert report["bucket_turn_counts"]["positive"] == 1  # t1 pass+pos+resolved
    assert report["bucket_turn_counts"]["negative"] == 1  # t2 fail+neg+escalated
    positive = yaml.safe_load((out / "positive.yaml").read_text())
    turn = positive[0]["turns"][0]
    assert turn["turn_id"] == "t1"
    assert turn["query"] == "q1"  # reconstructed from the result row
    assert turn["signals"]["curate"]["bucket"] == "positive"


def test_results_signals_take_precedence_over_eval_data(tmp_path: Path) -> None:
    """Signals on the result override those in the eval-data YAML."""
    results = tmp_path / "results.json"
    eval_data = tmp_path / "eval_data.yaml"
    out = tmp_path / "curate"
    # eval-data says t1 is negative-ish; the result says resolved+positive.
    _write_eval_data(
        eval_data,
        [
            {
                "conversation_group_id": "c1",
                "turns": [
                    {
                        "turn_id": "t1",
                        "query": "q1",
                        "signals": {"exit_reason": _es("negative", "escalated")},
                    }
                ],
            }
        ],
    )
    _write_results(
        results,
        [
            {
                "conversation_group_id": "c1",
                "turn_id": "t1",
                "result": "PASS",
                "signals": {
                    "user_feedback": _es("positive", "positive"),
                    "exit_reason": _es("positive", "resolved"),
                },
            }
        ],
    )

    report = curate(str(results), str(eval_data), str(out))
    assert report["bucket_turn_counts"]["positive"] == 1
    assert report["bucket_turn_counts"]["edge"] == 0


def test_curate_buckets_turns_and_writes_splits(tmp_path: Path) -> None:
    """Turns land in the right buckets and splits are written to disk."""
    eval_data = tmp_path / "eval_data.yaml"
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    _write_eval_data(eval_data, _base_conversations())
    _write_results(results, _results())

    report = curate(str(results), str(eval_data), str(out))

    assert report["bucket_turn_counts"]["positive"] == 1
    assert report["bucket_turn_counts"]["edge"] == 1
    assert report["bucket_turn_counts"]["unconfirmed"] == 1
    assert report["bucket_turn_counts"]["negative"] == 0

    positive = yaml.safe_load((out / "positive.yaml").read_text())
    assert positive[0]["turns"][0]["turn_id"] == "t1"
    # Curate label is embedded under the turn's signals.
    assert positive[0]["turns"][0]["signals"]["curate"]["bucket"] == "positive"


def test_curate_review_list_flags_edges(tmp_path: Path) -> None:
    """Edge turns needing review appear in the report and files are written."""
    eval_data = tmp_path / "eval_data.yaml"
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    _write_eval_data(eval_data, _base_conversations())
    _write_results(results, _results())

    report = curate(str(results), str(eval_data), str(out))

    review_ids = {r["turn_id"] for r in report["needs_review"]}
    assert "t2" in review_ids  # fail + positive feedback -> review=yes
    assert (out / "curate_report.md").exists()


def test_curate_skips_turns_without_verdict(tmp_path: Path) -> None:
    """Turns with only ERROR/SKIPPED or no result are skipped, not bucketed."""
    eval_data = tmp_path / "eval_data.yaml"
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    _write_eval_data(eval_data, _base_conversations())
    # Only ERROR for t1; t2/t3 absent entirely.
    _write_results(
        results,
        [{"conversation_group_id": "c1", "turn_id": "t1", "result": "ERROR"}],
    )

    report = curate(str(results), str(eval_data), str(out))
    assert report["skipped_turns"] == 3
    assert sum(report["bucket_turn_counts"].values()) == 0


def test_curate_accepts_dict_format_eval_data(tmp_path: Path) -> None:
    """Eval data in {metadata, conversations} dict format is supported."""
    eval_data = tmp_path / "eval_data.yaml"
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    _write_eval_data(eval_data, _base_conversations(), as_dict=True)
    _write_results(results, _results())

    report = curate(str(results), str(eval_data), str(out))
    assert report["bucket_turn_counts"]["positive"] == 1


def test_curate_handles_multiple_metrics_per_turn(tmp_path: Path) -> None:
    """A turn failing any metric is a fail verdict."""
    eval_data = tmp_path / "eval_data.yaml"
    results = tmp_path / "results.json"
    out = tmp_path / "curate"
    convs = [
        {
            "conversation_group_id": "c1",
            "turns": [
                {
                    "turn_id": "t1",
                    "query": "q",
                    "signals": {"user_feedback": _es("negative", "negative")},
                }
            ],
        }
    ]
    _write_eval_data(eval_data, convs)
    _write_results(
        results,
        [
            {"conversation_group_id": "c1", "turn_id": "t1", "result": "PASS"},
            {"conversation_group_id": "c1", "turn_id": "t1", "result": "FAIL"},
        ],
    )

    report = curate(str(results), str(eval_data), str(out))
    # fail + negative + absent -> negative
    assert report["bucket_turn_counts"]["negative"] == 1


def _arc_conversation() -> list:
    """One 3-turn conversation; only the terminal turn carries a positive signal."""
    return [
        {
            "conversation_group_id": "c1",
            "turns": [
                {"turn_id": "t1", "query": "q1"},
                {"turn_id": "t2", "query": "q2"},
                {
                    "turn_id": "t3",
                    "query": "q3",
                    "signals": {"exit_reason": _es("positive", "resolved")},
                },
            ],
        }
    ]


def _arc_results() -> list:
    return [
        {"conversation_group_id": "c1", "turn_id": t, "result": "PASS"}
        for t in ("t1", "t2", "t3")
    ]


def test_turn_scope_labels_only_signal_turn(tmp_path: Path) -> None:
    """Default (turn scope): only the signal-bearing turn is positive."""
    eval_data, results, out = (tmp_path / n for n in ("e.yaml", "r.json", "o"))
    _write_eval_data(eval_data, _arc_conversation())
    _write_results(results, _arc_results())

    report = curate(str(results), str(eval_data), str(out))
    assert report["bucket_turn_counts"]["positive"] == 1
    assert report["bucket_turn_counts"]["unconfirmed"] == 2


def test_conversation_level_buckets_per_conversation(tmp_path: Path) -> None:
    """level=conversation: conversation metric verdict vs outcome signal, one unit."""
    eval_data, results, out = (tmp_path / n for n in ("e.yaml", "r.json", "o"))
    _write_eval_data(
        eval_data,
        [
            {
                "conversation_group_id": "c1",
                "turns": [
                    {"turn_id": "t1", "query": "q1"},
                    {
                        "turn_id": "t2",
                        "query": "q2",
                        "signals": {"exit_reason": _es("negative", "escalated")},
                    },
                ],
            }
        ],
    )
    _write_results(
        results,
        [
            {"conversation_group_id": "c1", "turn_id": "t1", "result": "PASS"},
            {
                "conversation_group_id": "c1",
                "turn_id": None,
                "metric_identifier": "deepeval:conversation_completeness",
                "result": "FAIL",
            },
        ],
    )

    report = curate(str(results), str(eval_data), str(out), level="conversation")
    # completeness FAIL + escalated(neg) agree -> one negative conversation.
    assert report["bucket_turn_counts"]["negative"] == 1
    assert sum(report["bucket_turn_counts"].values()) == 1
    negative = yaml.safe_load((out / "negative.yaml").read_text())
    assert len(negative) == 1
    assert negative[0]["curate"]["bucket"] == "negative"
    assert len(negative[0]["turns"]) == 2  # whole conversation rides along


def test_conversation_level_skips_without_verdict(tmp_path: Path) -> None:
    """level=conversation: no conversation-level metric result -> skipped."""
    eval_data, results, out = (tmp_path / n for n in ("e.yaml", "r.json", "o"))
    _write_eval_data(eval_data, _arc_conversation())
    _write_results(results, _arc_results())  # turn metrics only, no conv-level row

    report = curate(str(results), str(eval_data), str(out), level="conversation")
    assert sum(report["bucket_turn_counts"].values()) == 0
    assert report["skipped_turns"] == 1


def test_threshold_override_rederives_pass_fail(tmp_path: Path) -> None:
    """curate.yaml thresholds re-derive PASS/FAIL from the stored score (no re-eval)."""
    eval_data, results, out, cfg = (
        tmp_path / n for n in ("e.yaml", "r.json", "o", "c.yaml")
    )
    _write_eval_data(
        eval_data,
        [
            {
                "conversation_group_id": "c1",
                "turns": [
                    {
                        "turn_id": "t1",
                        "query": "q1",
                        "signals": {"exit_reason": _es("positive", "resolved")},
                    }
                ],
            }
        ],
    )
    # Scored 0.6; eval-time PASS at threshold 0.5.
    _write_results(
        results,
        [
            {
                "conversation_group_id": "c1",
                "turn_id": "t1",
                "metric_identifier": "ragas:response_relevancy",
                "result": "PASS",
                "score": 0.6,
                "threshold": 0.5,
            }
        ],
    )
    cfg.write_text("thresholds:\n  ragas:response_relevancy: 0.8\n", encoding="utf-8")

    # At threshold 0.8 the score 0.6 re-derives to FAIL, which disagrees with the
    # positive signal -> edge.
    report = curate(str(results), str(eval_data), str(out), str(cfg))
    assert report["bucket_turn_counts"]["edge"] == 1
    assert report["bucket_turn_counts"]["positive"] == 0


def test_conversation_level_metrics_are_not_turns(tmp_path: Path) -> None:
    """Results rows with turn_id=None (conversation-level) never become turns."""
    results, out = tmp_path / "r.json", tmp_path / "o"
    _write_results(
        results,
        [
            {"conversation_group_id": "c1", "turn_id": "t1", "result": "PASS"},
            {"conversation_group_id": "c1", "turn_id": None, "result": "FAIL"},
        ],
    )
    report = curate(str(results), None, str(out))
    total = sum(report["bucket_turn_counts"].values())
    assert total == 1  # only the real turn t1, not the conversation-level aggregate


def test_effective_signals_are_persisted_on_emitted_turn(tmp_path: Path) -> None:
    """Result-carried signals (not YAML signals) are written onto the output turn."""
    eval_data, results, out = (tmp_path / n for n in ("e.yaml", "r.json", "o"))
    # YAML says positive; the result overrides with a negative signal + FAIL eval.
    _write_eval_data(
        eval_data,
        [
            {
                "conversation_group_id": "c1",
                "turns": [
                    {
                        "turn_id": "t1",
                        "query": "q1",
                        "signals": {"exit_reason": _es("positive", "resolved")},
                    }
                ],
            }
        ],
    )
    _write_results(
        results,
        [
            {
                "conversation_group_id": "c1",
                "turn_id": "t1",
                "result": "FAIL",
                "signals": {"exit_reason": _es("negative", "escalated")},
            }
        ],
    )
    curate(str(results), str(eval_data), str(out))
    negative = yaml.safe_load((out / "negative.yaml").read_text())
    turn = negative[0]["turns"][0]
    # The emitted evidence matches the label's basis (the result signal), not YAML.
    assert turn["signals"]["exit_reason"]["polarity"] == "negative"
    assert turn["signals"]["curate"]["bucket"] == "negative"


def test_input_only_eval_data_is_filled_from_results(tmp_path: Path) -> None:
    """A turn without a response in eval-data gets the evaluated one from results."""
    results, eval_data, out = (tmp_path / n for n in ("r.json", "e.yaml", "o"))
    _write_eval_data(
        eval_data,
        [{"conversation_group_id": "c1", "turns": [{"turn_id": "t1", "query": "q1"}]}],
    )
    _write_results(
        results,
        [
            {
                "conversation_group_id": "c1",
                "turn_id": "t1",
                "result": "PASS",
                "query": "ignored",
                "response": "r1",
                "signals": {"exit_reason": _es("positive", "resolved")},
            }
        ],
    )
    curate(str(results), str(eval_data), str(out))
    turn = yaml.safe_load((out / "positive.yaml").read_text())[0]["turns"][0]
    assert (turn["query"], turn["response"]) == ("q1", "r1")


def _conv_fail_row(conv_id: str = "c1") -> dict:
    """A conversation-level FAIL result row."""
    return {
        "conversation_group_id": conv_id,
        "turn_id": None,
        "metric_identifier": "deepeval:conversation_completeness",
        "result": "FAIL",
    }


def test_conversation_level_results_only_requires_eval_data(tmp_path: Path) -> None:
    """Conversation-level rows without turns or --eval-data fail loudly."""
    results, out = tmp_path / "r.json", tmp_path / "o"
    _write_results(results, [_conv_fail_row()])
    with pytest.raises(ValueError, match="pass --eval-data"):
        curate(str(results), None, str(out), level="conversation")


def test_conversation_level_emits_filled_content_and_effective_signals(
    tmp_path: Path,
) -> None:
    """Emitted turns carry result responses and the signals that drove the label."""
    eval_data, results, out = (tmp_path / n for n in ("e.yaml", "r.json", "o"))
    _write_eval_data(
        eval_data,
        [
            {
                "conversation_group_id": "c1",
                "turns": [
                    {
                        "turn_id": "t1",
                        "query": "q1",
                        "signals": {"user_feedback": _es("positive", "thumbs_up")},
                    }
                ],
            }
        ],
    )
    result_signal = {"user_feedback": _es("negative", "thumbs_down")}
    _write_results(
        results,
        [
            {
                "conversation_group_id": "c1",
                "turn_id": "t1",
                "result": "PASS",
                "query": "ignored",
                "response": "r1",
                "signals": result_signal,
            },
            _conv_fail_row(),
        ],
    )

    report = curate(str(results), str(eval_data), str(out), level="conversation")
    assert report["bucket_turn_counts"]["negative"] == 1
    turn = yaml.safe_load((out / "negative.yaml").read_text())[0]["turns"][0]
    assert (turn["query"], turn["response"]) == ("q1", "r1")
    assert turn["signals"] == result_signal
