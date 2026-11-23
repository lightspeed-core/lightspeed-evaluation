"""Post-run UAEM rollup: raw scores to a metric/indicator/criterion tree.

An EvaluationResult is one row per (conversation, turn, metric). There is no
level above metric except quality_score, a flat weighted mean over hand-listed
metric ids, which can express neither an indicator tier nor a child transform.
So the UAEM taxonomy rollup runs after the pipeline rather than inside it.

It reads the raw-score sink rather than the results CSV: the reported score is
already normalised into [0, 1], and the taxonomy must apply that transform
exactly once, after the mean across rows.

Run on its own with::

    uv run python -m lightspeed_evaluation.core.output.uaem_rollup
"""

import argparse
import csv
import json
import logging
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from lightspeed_evaluation.core.metrics.uaem.common import DEFAULT_RAW_SCORE_PATH

logger = logging.getLogger(__name__)

OFFICIAL_OUTPUT_COLUMNS = ["model_nm", "type", "parent", "name", "value"]


def _rollup() -> Callable[..., Any]:
    """Return the metric library's own rollup entry point.

    Imported lazily: the metric library ships with the ``uaem-poc`` extra.
    """
    from client_side import rollup_specs  # pylint: disable=import-outside-toplevel

    return rollup_specs


def read_scores(path: Path, field: str) -> dict[str, dict[str, list[float]]]:
    """Group one score column by framework, then metric.

    Args:
        path: JSONL file written by RawScoreSink.
        field: ``raw_score`` (native scale, what the taxonomy needs) or
            ``lse_score`` (the [0, 1] value the framework stored).

    Returns:
        framework -> metric -> list of scores.
    """
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            grouped[row["framework"]][row["metric"]].append(row[field])
    return grouped


def mean_per_metric(by_metric: dict[str, list[float]]) -> dict[str, Optional[float]]:
    """Mean each metric across rows. Mean first, formula second."""
    return {
        name: (sum(scores) / len(scores) if scores else None)
        for name, scores in sorted(by_metric.items())
    }


def quality_score_equivalent(
    metric_means: dict[str, Optional[float]],
) -> Optional[float]:
    """Compute what quality_score can express: a flat mean over metric ids.

    Applied to the [0, 1] scores actually stored, so a signed metric enters
    already transformed and there is no indicator tier. Reported next to the
    tree to show concretely what the existing aggregation cannot say.
    """
    present = [value for value in metric_means.values() if value is not None]
    return sum(present) / len(present) if present else None


def official_rows(
    model_nm: str, metric_means: dict[str, Optional[float]], rolled: Any
) -> list[dict[str, Any]]:
    """Build long-form rows: model_nm, type, parent, name, value.

    Args:
        model_nm: Identifier for the scored system; the framework name here.
        metric_means: Metric name to mean score across rows.
        rolled: RollupResult from the metric library.

    Returns:
        One row per metric, indicator, criterion and domain.
    """
    from metrics.hierarchy import (  # pylint: disable=import-outside-toplevel
        get_evaluation_criterion,
        get_indicator,
    )

    rows = [
        {
            "model_nm": model_nm,
            "type": "metric",
            "parent": _indicator_of(name, rolled),
            "name": name,
            "value": value,
        }
        for name, value in metric_means.items()
    ]
    rows += [
        {
            "model_nm": model_nm,
            "type": "indicator",
            "parent": get_indicator(name).evaluation_criterion,
            "name": name,
            "value": level.score,
        }
        for name, level in sorted(rolled.indicator_scores.items())
    ]
    rows += [
        {
            "model_nm": model_nm,
            "type": "evaluation_criterion",
            "parent": get_evaluation_criterion(name).domain,
            "name": name,
            "value": level.score,
        }
        for name, level in sorted(rolled.evaluation_criterion_scores.items())
    ]
    rows += [
        {
            "model_nm": model_nm,
            "type": "domain",
            "parent": None,
            "name": name,
            "value": None,
        }
        for name in rolled.domain_names
    ]
    return rows


def _indicator_of(metric_name: str, rolled: Any) -> Optional[str]:
    """Find the indicator a metric was rolled up under."""
    for indicator_name, level in rolled.indicator_scores.items():
        if metric_name in level.children:
            return indicator_name
    return None


def write_csv(target: Path, rows: list[dict[str, Any]]) -> None:
    """Write official_output_data rows to ``target``."""
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OFFICIAL_OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_tree(
    framework: str,
    target: Path,
    rows: list[dict[str, Any]],
    quality: Optional[float],
) -> None:
    """Print the rollup tree and the quality_score contrast."""
    print(f"\n=== {framework} -> {target} ===")
    for row in rows:
        value = "null" if row["value"] is None else f"{row['value']:.4f}"
        print(f"  {row['type']:<20} {row['name']:<30} {value}")
    print(
        "  quality_score equivalent (flat mean, no indicator tier): "
        f"{'null' if quality is None else f'{quality:.4f}'}"
    )


def report(raw_scores_path: Path, output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Write official_output_data per framework and return the rows.

    Args:
        raw_scores_path: JSONL file written by RawScoreSink.
        output_dir: Directory to write the CSV files into.

    Returns:
        framework -> the rows written for it.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rollup = _rollup()
    grouped = read_scores(raw_scores_path, "raw_score")
    grouped_lse = read_scores(raw_scores_path, "lse_score")
    all_rows: dict[str, list[dict[str, Any]]] = {}

    for framework, by_metric in sorted(grouped.items()):
        metric_means = mean_per_metric(by_metric)
        rolled = rollup(metric_means)
        rows = official_rows(framework, metric_means, rolled)
        all_rows[framework] = rows

        target = output_dir / f"official_output_data_{framework}.csv"
        write_csv(target, rows)
        print_tree(
            framework,
            target,
            rows,
            quality_score_equivalent(mean_per_metric(grouped_lse[framework])),
        )

    return all_rows


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-scores", default=DEFAULT_RAW_SCORE_PATH, type=Path)
    parser.add_argument("--output-dir", default="results", type=Path)
    args = parser.parse_args()
    report(args.raw_scores, args.output_dir)


if __name__ == "__main__":
    main()
