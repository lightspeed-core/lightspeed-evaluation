#!/usr/bin/env python3
"""Gate a lightspeed-eval run in CI and render its results.

``lightspeed-eval`` exits 0 whenever a run *completes*, regardless of pass
rate, so a bare CLI invocation never fails a pipeline on a quality
regression. This script supplies the missing gate.

It does three things:

1. Reads the aggregated statistics from a run's ``*_summary.json`` and exits
   non-zero if any configured threshold is breached.
2. Emits minimal JUnit XML so GitLab renders per-conversation and per-tag
   results natively, the same as unit tests.
3. Optionally posts a short Markdown summary to the merge request.

Only the aggregated ``summary_stats`` sections are read. The ``results``
array, which holds raw model responses, is never opened.

Dependencies: Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

DEFAULT_MIN_PASS_RATE = 90.0
DEFAULT_MAX_ERROR_RATE = 15.0

GITLAB_TOKEN_ENV = "GITLAB_EVAL_TOKEN"


class GateError(Exception):
    """Raised when the report files cannot be read or understood."""


def find_latest(output_dir: Path, suffix: str) -> Optional[Path]:
    """Return the newest report file ending in ``suffix``, or None.

    Report filenames are timestamp-prefixed (``<base>_summary.json``), and an
    output directory may accumulate several runs, so always resolve by
    modification time rather than assuming a fixed name.
    """
    matches = sorted(
        output_dir.glob(f"*{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return matches[0] if matches else None


def load_summary(output_dir: Path) -> tuple[dict[str, Any], Path]:
    """Load the newest summary report's aggregated statistics."""
    path = find_latest(output_dir, "_summary.json")
    if path is None:
        raise GateError(
            f"No *_summary.json found in {output_dir}. "
            "The evaluation did not produce a report - check the job log above."
        )
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"Could not read {path}: {exc}") from exc

    stats = data.get("summary_stats")
    if not isinstance(stats, dict) or "overall" not in stats:
        raise GateError(f"{path} has no summary_stats.overall section.")
    return stats, path


def check_thresholds(stats: dict[str, Any], args: argparse.Namespace) -> list[str]:
    """Return a list of threshold breaches; empty means the gate passes."""
    overall = stats["overall"]
    breaches = []

    total = overall.get("TOTAL", 0)
    if total == 0:
        return ["No evaluations ran (TOTAL=0) - treating as a failure."]

    if total < args.min_evaluations:
        breaches.append(
            f"Sample size {total} is below --min-evaluations "
            f"{args.min_evaluations}; the pass rate is not meaningful."
        )

    pass_rate = overall.get("pass_rate", 0.0)
    if pass_rate < args.min_pass_rate:
        breaches.append(
            f"Pass rate {pass_rate:.1f}% is below --min-pass-rate "
            f"{args.min_pass_rate:.1f}%."
        )

    error_rate = overall.get("error_rate", 0.0)
    if error_rate > args.max_error_rate:
        breaches.append(
            f"Error rate {error_rate:.1f}% exceeds --max-error-rate "
            f"{args.max_error_rate:.1f}%."
        )

    return breaches


def build_junit(stats: dict[str, Any], breaches: list[str]) -> ET.ElementTree:
    """Render the aggregated statistics as minimal JUnit XML.

    One testcase per conversation and per tag, so a score drop is attributed
    to a specific component rather than reported as "something got worse".
    """
    overall = stats["overall"]
    suites = ET.Element("testsuites")
    suite = ET.SubElement(
        suites,
        "testsuite",
        name="lightspeed-eval",
        tests=str(overall.get("TOTAL", 0)),
        failures=str(overall.get("FAIL", 0)),
        errors=str(overall.get("ERROR", 0)),
        skipped=str(overall.get("SKIPPED", 0)),
    )

    for group in ("by_conversation", "by_tag"):
        for name, group_stats in (stats.get(group) or {}).items():
            case = ET.SubElement(
                suite,
                "testcase",
                classname=group.removeprefix("by_"),
                name=str(name),
            )
            failed = group_stats.get("fail", 0)
            errored = group_stats.get("error", 0)
            detail = (
                f"PASS={group_stats.get('pass', 0)} FAIL={failed} "
                f"ERROR={errored} pass_rate={group_stats.get('pass_rate', 0.0):.1f}%"
            )
            if errored:
                ET.SubElement(case, "error", message=detail).text = detail
            elif failed:
                ET.SubElement(case, "failure", message=detail).text = detail

    if breaches:
        gate = ET.SubElement(suite, "testcase", classname="gate", name="thresholds")
        text = "\n".join(breaches)
        ET.SubElement(gate, "failure", message="Threshold breach").text = text

    return ET.ElementTree(suites)


def _group_table(title: str, label: str, groups: dict[str, Any]) -> list[str]:
    """Render a by_metric/by_tag style section as a Pass/Fail/Error table."""
    if not groups:
        return []
    lines = [
        f"**{title}**",
        "",
        f"| {label} | Pass | Fail | Error | Pass rate |",
        "|---|---|---|---|---|",
    ]
    for name, group in sorted(groups.items()):
        lines.append(
            f"| {name} | {group.get('pass', 0)} | {group.get('fail', 0)} "
            f"| {group.get('error', 0)} | {group.get('pass_rate', 0.0):.1f}% |"
        )
    lines.append("")
    return lines


def build_markdown(stats: dict[str, Any], breaches: list[str]) -> str:
    """Build the merge request comment body."""
    overall = stats["overall"]
    verdict = "❌ FAILED" if breaches else "✅ PASSED"
    lines = [f"### lightspeed-eval evaluation result: {verdict}", ""]

    if breaches:
        lines += ["**Threshold breaches**", ""]
        lines += [f"- {breach}" for breach in breaches]
        lines.append("")

    lines += [
        "**Overall**",
        "",
        "|  | Count | Rate |",
        "|---|---|---|",
        f"| TOTAL | {overall.get('TOTAL', 0)} | - |",
        f"| PASS | {overall.get('PASS', 0)} | {overall.get('pass_rate', 0.0):.1f}% |",
        f"| FAIL | {overall.get('FAIL', 0)} | {overall.get('fail_rate', 0.0):.1f}% |",
        f"| ERROR | {overall.get('ERROR', 0)} | {overall.get('error_rate', 0.0):.1f}% |",
        f"| SKIPPED | {overall.get('SKIPPED', 0)} "
        f"| {overall.get('skipped_rate', 0.0):.1f}% |",
        f"| Total tokens | {overall.get('total_tokens', 0)} | - |",
        "",
    ]

    lines += _group_table("By metric", "Metric", stats.get("by_metric") or {})
    lines += _group_table("By tag", "Tag", stats.get("by_tag") or {})

    job_url = os.environ.get("CI_JOB_URL")
    if job_url:
        lines.append(f"[Full report artifacts]({job_url}/artifacts/browse)")
    return "\n".join(lines)


def post_mr_comment(body: str) -> None:
    """Post the summary to the merge request, or explain why it was skipped.

    Note: ``CI_JOB_TOKEN`` is not accepted on the notes API. This needs a
    project or group access token with ``api`` scope, exposed as a masked CI
    variable. A missing token is a warning, never a pipeline failure - the
    JUnit report already carries the result.
    """
    token = os.environ.get(GITLAB_TOKEN_ENV)
    api_url = os.environ.get("CI_API_V4_URL")
    project_id = os.environ.get("CI_PROJECT_ID")
    mr_iid = os.environ.get("CI_MERGE_REQUEST_IID")

    if not token:
        print(
            f"NOTE: ${GITLAB_TOKEN_ENV} is not set, skipping the MR comment. "
            "CI_JOB_TOKEN cannot post notes; create a project access token "
            "with 'api' scope and expose it as a masked CI variable.",
            file=sys.stderr,
        )
        return
    if not (api_url and project_id and mr_iid):
        print(
            "NOTE: not a merge request pipeline, skipping the MR comment.",
            file=sys.stderr,
        )
        return

    # CI_API_V4_URL is supplied by GitLab itself and is always https, so the
    # URL scheme here is not attacker-controlled.
    url = f"{api_url}/projects/{project_id}/merge_requests/{mr_iid}/notes"
    if not url.startswith("https://"):
        print(f"NOTE: refusing non-https API URL {api_url}.", file=sys.stderr)
        return

    request = urllib.request.Request(
        url,
        data=json.dumps({"body": body}).encode("utf-8"),
        headers={"PRIVATE-TOKEN": token, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            print(f"Posted MR comment (HTTP {response.status}).")
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"NOTE: could not post the MR comment: {exc}", file=sys.stderr)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path, help="lightspeed-eval --output-dir")
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=float(os.environ.get("EVAL_MIN_PASS_RATE", DEFAULT_MIN_PASS_RATE)),
        help="Minimum overall pass rate as a percentage, 0-100 (default: 90).",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=float(os.environ.get("EVAL_MAX_ERROR_RATE", DEFAULT_MAX_ERROR_RATE)),
        help="Maximum overall error rate as a percentage, 0-100 (default: 15).",
    )
    parser.add_argument(
        "--min-evaluations",
        type=int,
        default=1,
        help="Fail if fewer than this many evaluations ran (default: 1).",
    )
    parser.add_argument("--junit-out", type=Path, default=None, help="JUnit XML path.")
    parser.add_argument(
        "--post-mr-comment",
        action="store_true",
        help=f"Post a summary to the MR. Needs ${GITLAB_TOKEN_ENV}.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help=(
            "Compute and report threshold breaches but always exit 0. For the "
            "Observe rollout stage, where results should be visible without "
            "putting any merge at risk (see SKILL.md Step 7)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point. Returns 0 when every threshold holds, 1 otherwise."""
    args = parse_args(argv)

    try:
        stats, summary_path = load_summary(args.output_dir)
        breaches = check_thresholds(stats, args)
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Read {summary_path}")
    print(build_markdown(stats, breaches))

    if args.junit_out:
        tree = build_junit(stats, breaches)
        ET.indent(tree)
        tree.write(args.junit_out, encoding="utf-8", xml_declaration=True)
        print(f"Wrote {args.junit_out}")

    if args.post_mr_comment:
        post_mr_comment(build_markdown(stats, breaches))

    if breaches:
        print("\nEvaluation gate FAILED:", file=sys.stderr)
        for breach in breaches:
            print(f"  - {breach}", file=sys.stderr)
        if args.report_only:
            print("(--report-only: not failing the pipeline)", file=sys.stderr)
            return 0
        return 1

    print("\nEvaluation gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
