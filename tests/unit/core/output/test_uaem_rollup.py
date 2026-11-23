"""Unit tests for the post-run UAEM taxonomy rollup.

Skipped unless the ``uaem-poc`` extra is installed.
"""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("client_side", reason="requires the uaem-poc extra")

# pylint: disable=wrong-import-position
from lightspeed_evaluation.core.metrics.uaem import to_lse_score
from lightspeed_evaluation.core.output.uaem_rollup import report

FRAMEWORK = "uaem_client"


def raw_row(metric: str, turn_id: str, raw_score: float) -> dict[str, Any]:
    """Build one raw-score sink row."""
    return {
        "framework": FRAMEWORK,
        "metric": metric,
        "conversation_group_id": "c",
        "turn_id": turn_id,
        "level": "turn",
        "raw_score": raw_score,
        "lse_score": to_lse_score(
            raw_score,
            score_min=-1.0 if metric.startswith("granularity") else 0.0,
            score_max=1.0,
        ),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write raw-score rows as JSONL."""
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


class TestUAEMRollup:
    """Tests for report()."""

    def test_emits_the_full_taxonomy_tree(self, tmp_path: Path) -> None:
        """Three metric rows, two indicator, one criterion, one domain."""
        raw = tmp_path / "raw.jsonl"
        write_rows(
            raw,
            [
                raw_row("req_coverage_prop_model", "t1", 0.8),
                raw_row("scope_containment_prop_model", "t1", 0.6),
                raw_row("granularity_fit_score_model", "t1", -0.5),
            ],
        )

        produced = report(raw, tmp_path)

        rows = produced[FRAMEWORK]
        kinds = [row["type"] for row in rows]
        assert kinds.count("metric") == 3
        assert kinds.count("indicator") == 2
        assert kinds.count("evaluation_criterion") == 1
        assert kinds.count("domain") == 1
        assert (tmp_path / f"official_output_data_{FRAMEWORK}.csv").exists()

    def test_indicator_applies_the_child_transform(self, tmp_path: Path) -> None:
        """topic_fidelity = weighted_mean(scope, 1 - |granularity|)."""
        raw = tmp_path / "raw.jsonl"
        write_rows(
            raw,
            [
                raw_row("scope_containment_prop_model", "t1", 0.6),
                raw_row("granularity_fit_score_model", "t1", -0.5),
            ],
        )

        produced = report(raw, tmp_path)

        topic_fidelity = next(
            row for row in produced[FRAMEWORK] if row["name"] == "topic_fidelity"
        )
        assert topic_fidelity["value"] == pytest.approx(0.55)

    def test_uses_raw_scores_so_the_transform_lands_once(self, tmp_path: Path) -> None:
        """Granularity rows of -1 and +1 roll up to 1.0, not 0.0.

        1 - |mean(-1, 1)| = 1.0, while mean(1 - |-1|, 1 - |1|) = 0.0. The
        reported scores are already transformed, so reading them instead of
        the raw ones would invert the verdict.
        """
        raw = tmp_path / "raw.jsonl"
        write_rows(
            raw,
            [
                raw_row("granularity_fit_score_model", "t1", -1.0),
                raw_row("granularity_fit_score_model", "t2", 1.0),
                raw_row("scope_containment_prop_model", "t1", 1.0),
            ],
        )

        produced = report(raw, tmp_path)

        topic_fidelity = next(
            row for row in produced[FRAMEWORK] if row["name"] == "topic_fidelity"
        )
        assert topic_fidelity["value"] == pytest.approx(1.0)
