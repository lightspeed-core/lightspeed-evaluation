"""Unit tests for the in-memory uaem_client rollup.

The rollup's own arithmetic belongs to the metric library and is tested
there. What is tested here is the part this project owns: which of a run's
results reach it, on which scale, and how they are grouped.
"""

from typing import Any, Optional

import pytest

pytest.importorskip("client_side", reason="requires the uaem-client-side-poc extra")

# pylint: disable=wrong-import-position
from lightspeed_evaluation.core.metrics.uaem import (
    UNKNOWN_AGENT,
    build_rollup_summary,
)
from lightspeed_evaluation.core.models import EvaluationResult


def result(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    metric: str,
    raw_score: Optional[float],
    *,
    framework: str = "uaem_client",
    agent: Optional[str] = "chat",
    turn_id: Optional[str] = "t1",
    score: float = 0.5,
) -> EvaluationResult:
    """Build one result row the way the evaluator would."""
    return EvaluationResult(
        conversation_group_id="c1",
        agent=agent,
        turn_id=turn_id,
        metric_identifier=f"{framework}:{metric}",
        result="PASS",
        score=score,
        raw_score=raw_score,
    )


def indicators(tree: dict[str, Any]) -> dict[str, Optional[float]]:
    """Pull the indicator scores out of a rolled-up tree."""
    return {name: level["score"] for name, level in tree["indicator_scores"].items()}


class TestWhatReachesTheRollup:
    """Which results are counted, and which are skipped."""

    def test_a_run_without_the_framework_produces_no_section(self) -> None:
        """An unrelated run should not grow an empty ``rollup`` key."""
        assert (
            build_rollup_summary([result("ragas_metric", 0.5, framework="ragas")])
            is None
        )

    def test_no_results_at_all_produce_no_section(self) -> None:
        """An empty run has nothing to roll up."""
        assert build_rollup_summary([]) is None

    def test_results_without_a_native_score_are_skipped(self) -> None:
        """A metric that could not run contributes nothing, not a zero."""
        assert build_rollup_summary([result("req_coverage_prop_model", None)]) is None

    def test_other_frameworks_in_the_same_run_are_ignored(self) -> None:
        """A mixed run rolls up only what this framework scored."""
        summary = build_rollup_summary(
            [
                result("req_coverage_prop_model", 0.8),
                result("faithfulness", 0.9, framework="ragas"),
            ]
        )

        assert summary is not None
        metrics = summary["chat"]["turn"]["metric_scores"]
        assert set(metrics) == {"req_coverage_prop_model"}


class TestScale:
    """The rollup reads the native score, never the reported one."""

    def test_the_indicator_formula_lands_exactly_once(self) -> None:
        """Granularity rows of -1 and +1 are 'right on average'.

        ``1 - |mean(-1, 1)| = 1.0``. Feeding the already-reported scores in
        would give ``mean(0.0, 0.0) = 0.0`` — the opposite verdict, from
        the same two judgments.
        """
        summary = build_rollup_summary(
            [
                result("granularity_fit_score_model", -1.0, score=0.0),
                result("granularity_fit_score_model", 1.0, score=0.0),
                result("scope_containment_prop_model", 1.0, score=1.0),
            ]
        )

        assert summary is not None
        assert indicators(summary["chat"]["turn"])["topic_fidelity"] == pytest.approx(
            1.0
        )

    def test_metric_rows_carry_the_mean_of_the_native_scores(self) -> None:
        """Rows are averaged before the taxonomy sees them."""
        summary = build_rollup_summary(
            [
                result("req_coverage_prop_model", 1.0),
                result("req_coverage_prop_model", 0.5),
            ]
        )

        assert summary is not None
        metrics = summary["chat"]["turn"]["metric_scores"]
        assert metrics["req_coverage_prop_model"] == pytest.approx(0.75)


class TestGrouping:
    """One tree per agent, per evaluation level."""

    def test_two_agents_in_one_run_get_two_trees(self) -> None:
        """The tree describes the system scored, not the run."""
        summary = build_rollup_summary(
            [
                result("req_coverage_prop_model", 1.0, agent="chat"),
                result("req_coverage_prop_model", 0.0, agent="docs"),
            ]
        )

        assert summary is not None
        assert set(summary) == {"chat", "docs"}
        assert summary["chat"]["turn"]["metric_scores"][
            "req_coverage_prop_model"
        ] == pytest.approx(1.0)
        assert summary["docs"]["turn"]["metric_scores"][
            "req_coverage_prop_model"
        ] == pytest.approx(0.0)

    def test_turn_and_conversation_levels_stay_apart(self) -> None:
        """They are means over different populations, so they cannot merge."""
        summary = build_rollup_summary(
            [
                result("req_coverage_prop_model", 1.0, turn_id="t1"),
                result("req_coverage_prop_model", 0.0, turn_id=None),
            ]
        )

        assert summary is not None
        assert set(summary["chat"]) == {"turn", "conversation"}
        assert summary["chat"]["conversation"]["metric_scores"][
            "req_coverage_prop_model"
        ] == pytest.approx(0.0)

    def test_results_with_no_agent_group_under_a_placeholder(self) -> None:
        """An offline run over pre-populated responses names no agent."""
        summary = build_rollup_summary(
            [result("req_coverage_prop_model", 1.0, agent=None)]
        )

        assert summary is not None
        assert set(summary) == {UNKNOWN_AGENT}


class TestShape:
    """What the ``rollup`` section of summary.json actually contains."""

    def test_the_tree_reaches_every_level_of_the_taxonomy(self) -> None:
        """Metric, indicator, evaluation criterion and domain all appear."""
        summary = build_rollup_summary(
            [
                result("req_coverage_prop_model", 0.8),
                result("scope_containment_prop_model", 0.6),
                result("granularity_fit_score_model", -0.5),
            ]
        )

        assert summary is not None
        tree = summary["chat"]["turn"]
        assert set(tree["metric_scores"]) == {
            "req_coverage_prop_model",
            "scope_containment_prop_model",
            "granularity_fit_score_model",
        }
        assert set(tree["indicator_scores"]) == {"completeness", "topic_fidelity"}
        assert set(tree["evaluation_criterion_scores"]) == {"coverage"}
        assert tree["domain_names"] == ["output_quality"]

    def test_the_tree_is_json_serialisable(self) -> None:
        """It is embedded in summary.json, so it must survive json.dumps."""
        import json  # pylint: disable=import-outside-toplevel

        summary = build_rollup_summary([result("req_coverage_prop_model", 0.8)])

        assert json.loads(json.dumps(summary)) == summary
