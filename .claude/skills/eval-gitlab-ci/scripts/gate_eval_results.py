#!/usr/bin/env python3
"""Gate a lightspeed-eval run in CI and render its results.

``lightspeed-eval`` exits 0 whenever a run *completes*, regardless of pass
rate, so a bare CLI invocation never fails a pipeline on a regression. This
script supplies the missing gate.

It does three things:

1. Reads the aggregated statistics from the run's ``*_summary.json`` report(s)
   - combining them first if the run used multiple agents and/or
   ``repeat > 1`` and so wrote one per run - and exits non-zero if any
   configured threshold is breached.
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
import math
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


def _parse_rate(raw: str, source: str = "") -> float:
    """Parse a percentage threshold, or raise ``ValueError``.

    ``source`` names where the value came from, for the message; argparse
    adds the option name itself, so the command-line path leaves it empty.

    Rejects anything that is not a finite number in the inclusive 0-100
    range. ``float()`` alone accepts ``nan`` and ``inf``: a NaN threshold
    makes every ``<``/``>`` comparison in `check_thresholds` false, so the
    gate would silently pass every run, and an out-of-range one is either
    always or never breached. Both are configuration mistakes worth failing
    loudly on. 0 and 100 are valid (gate disabled / nothing may fail).
    """
    prefix = f"{source}: " if source else ""
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{prefix}{raw!r} is not a number.") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError(
            f"{prefix}{raw!r} must be a finite percentage between 0 and 100."
        )
    return value


def _rate_arg(raw: str) -> float:
    """``argparse`` type for a percentage threshold given on the command line."""
    try:
        return _parse_rate(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _env_rate(name: str, default: float, parser: argparse.ArgumentParser) -> float:
    """Read a percentage CI variable, falling back to ``default`` if unset/empty.

    A GitLab CI variable that is defined but left empty is common (e.g. a
    project variable declared with no value), and ``float("")`` would
    otherwise crash with a bare traceback. Resolved after parsing, and only
    when the option was not given on the command line, so an explicit flag
    still works when the matching variable holds junk.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return _parse_rate(raw, f"${name}")
    except ValueError as exc:
        parser.error(str(exc))
        raise  # unreachable: parser.error exits, but keeps the type checker happy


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


def find_nested_summaries(output_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return (``*_summary.json`` paths, crashed run dirs) for the latest run.

    An agent-orchestrated run (``agents:`` configured, possibly multiple
    agents and/or ``repeat > 1``) writes each run's own reports under
    ``eval_<timestamp>/<agent>/run_<N>/`` rather than flat in ``output_dir``
    (``pipeline/behavioral/orchestrator.py``). lightspeed-eval only copies
    reports up to the flat ``output_dir`` when exactly one agent ran exactly
    once (``runner/evaluation.py``'s ``_copy_flat_output``); any other
    combination of agents/repeats exists only in the nested layout, where
    ``find_latest`` alone would find nothing. Returns ``([], [])`` in offline
    mode, where there is no ``eval_*`` nesting at all.

    The second element lists ``run_<N>`` directories with no
    ``*_summary.json``. ``orchestrator.py`` creates ``run_output_dir`` up
    front and leaves it empty in two cases that its own artifacts do not
    distinguish: the run crashed before writing a report, or it succeeded
    with nothing to do because no selected conversation routed to that agent
    (``_run_single`` returns early on an empty filter, and the
    ``runs_succeeded`` count in ``eval_report.json`` counts loadable
    summaries, so it is short in both cases). Callers surface these as one
    breach naming both causes rather than raising here, so a run that
    produced no report doesn't suppress the report for the rest.
    """
    eval_dirs = list(output_dir.glob("eval_*"))
    if not eval_dirs:
        return [], []

    # Only the most recent execution - output_dir can accumulate eval_<ts>
    # trees from several pipeline retries, and the %Y%m%d_%H%M%S timestamp
    # sorts lexically. Resolved before looking at summaries at all, so an
    # execution that produced none isn't invisible to this selection.
    latest_eval_dir = max(eval_dirs, key=lambda p: p.name)

    run_dirs = list(latest_eval_dir.glob("*/run_*"))
    if not run_dirs:
        return [], []

    summaries = []
    missing = []
    for run_dir in run_dirs:
        matches = sorted(
            run_dir.glob("*_summary.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            summaries.append(matches[0])
        else:
            missing.append(run_dir)

    return summaries, missing


def _sum_counts(
    dicts: list[dict[str, Any]], keys: tuple[str, str, str, str]
) -> dict[str, Any]:
    """Sum PASS/FAIL/ERROR/SKIPPED-shaped counts across dicts and derive rates.

    ``keys`` gives the (total_or_pass, fail, error, skipped) key names, since
    ``overall`` uses uppercase keys (``TOTAL``/``PASS``/...) and per-group
    dicts (by_metric/by_conversation/by_tag) use lowercase ones with no
    overall total key - the group's total is just the sum of its own parts.
    """
    pass_key, fail_key, error_key, skipped_key = keys
    passed = sum(d.get(pass_key, 0) for d in dicts)
    failed = sum(d.get(fail_key, 0) for d in dicts)
    error = sum(d.get(error_key, 0) for d in dicts)
    skipped = sum(d.get(skipped_key, 0) for d in dicts)
    total = passed + failed + error + skipped
    return {
        pass_key: passed,
        fail_key: failed,
        error_key: error,
        skipped_key: skipped,
        "pass_rate": (passed / total * 100) if total else 0.0,
        "fail_rate": (failed / total * 100) if total else 0.0,
        "error_rate": (error / total * 100) if total else 0.0,
        "skipped_rate": (skipped / total * 100) if total else 0.0,
    }


def _merge_overall(overalls: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine several ``overall`` dicts (one per run) into one."""
    merged = _sum_counts(overalls, ("PASS", "FAIL", "ERROR", "SKIPPED"))
    merged["TOTAL"] = (
        merged["PASS"] + merged["FAIL"] + merged["ERROR"] + merged["SKIPPED"]
    )
    merged["total_tokens"] = sum(d.get("total_tokens", 0) for d in overalls)
    return merged


def _merge_groups(group_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine several by_metric/by_conversation/by_tag dicts into one.

    Score statistics (mean/median/std/...) are dropped rather than
    (incorrectly) summed or averaged - the gate never reads them.
    """
    by_key: dict[str, list[dict[str, Any]]] = {}
    for groups in group_dicts:
        for name, group in groups.items():
            by_key.setdefault(name, []).append(group)
    return {
        name: _sum_counts(entries, ("pass", "fail", "error", "skipped"))
        for name, entries in by_key.items()
    }


def merge_summaries(paths: list[Path]) -> dict[str, Any]:
    """Load and combine several ``*_summary.json`` reports into one stats dict."""
    all_stats = []
    for path in paths:
        try:
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise GateError(f"Could not read {path}: {exc}") from exc
        stats = data.get("summary_stats")
        if not isinstance(stats, dict) or "overall" not in stats:
            raise GateError(f"{path} has no summary_stats.overall section.")
        all_stats.append(stats)

    return {
        "overall": _merge_overall([s["overall"] for s in all_stats]),
        "by_metric": _merge_groups([s.get("by_metric") or {} for s in all_stats]),
        "by_conversation": _merge_groups(
            [s.get("by_conversation") or {} for s in all_stats]
        ),
        "by_tag": _merge_groups([s.get("by_tag") or {} for s in all_stats]),
    }


def load_summary(output_dir: Path) -> tuple[dict[str, Any], str, list[str]]:
    """Load the current execution's aggregated statistics.

    Combines every run's ``*_summary.json`` when they're nested under
    ``eval_<timestamp>/<agent>/run_<N>/`` (see `find_nested_summaries`); reads
    the single newest flat ``*_summary.json`` otherwise (offline mode, or the
    1-agent/1-repeat case lightspeed-eval also copies flat).

    Returns the stats, a human-readable description of what was read (the
    report count, not just a path, since a nested execution merges several
    reports into one and a directory name alone doesn't say so), and any
    extra breach messages that don't come from `check_thresholds` - namely a
    run under a nested execution that wrote no report, which is reported as
    a breach on the merged survivors rather than aborting the whole gate.
    """
    nested, missing = find_nested_summaries(output_dir)
    extra_breaches = []
    if missing:
        eval_dir = missing[0].parent.parent
        extra_breaches.append(
            f"{len(missing)} of {len(nested) + len(missing)} run(s) under "
            f"{eval_dir} produced no *_summary.json - either the run crashed "
            "before writing a report, or no selected conversation routed to "
            "that agent (check the job log; if the agent is expected to have "
            "no cases in this subset, drop it from agents.default.agent for "
            "the CI run): " + ", ".join(str(p) for p in missing)
        )

    if nested:
        eval_dir = nested[0].parents[2]
        desc = f"{len(nested)} *_summary.json report(s) merged from {eval_dir}"
        if missing:
            desc += f" ({len(missing)} run(s) wrote no report, see breach above)"
        return merge_summaries(nested), desc, extra_breaches

    if missing:
        # No run under the latest execution wrote a report - nothing to
        # merge. check_thresholds will turn the resulting TOTAL=0 into its
        # own breach; the message above still explains why.
        return (
            merge_summaries([]),
            f"0 *_summary.json reports ({len(missing)} run(s) wrote none)",
            extra_breaches,
        )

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

    # Only this flat, single-report path is directly exposed to the upstream
    # file's schema - the nested/merged path always constructs pass_rate and
    # error_rate itself via `_sum_counts`. A silent default here would read a
    # dropped key as "0% errors, no breach" instead of the schema drift it is.
    missing_keys = [k for k in ("pass_rate", "error_rate") if k not in stats["overall"]]
    if missing_keys:
        raise GateError(
            f"{path}'s summary_stats.overall is missing "
            f"{', '.join(missing_keys)} - cannot evaluate thresholds."
        )
    return stats, f"1 *_summary.json report: {path}", []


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
            f"Pass rate {pass_rate:.2f}% is below --min-pass-rate "
            f"{args.min_pass_rate:.2f}%."
        )

    error_rate = overall.get("error_rate", 0.0)
    if error_rate > args.max_error_rate:
        breaches.append(
            f"Error rate {error_rate:.2f}% exceeds --max-error-rate "
            f"{args.max_error_rate:.2f}%."
        )

    return breaches


def _add_group_result(case: ET.Element, group_stats: dict[str, Any]) -> Optional[str]:
    """Attach the error/failure/skipped child a by_conversation/by_tag case needs.

    Returns which child was attached (``"error"``/``"failure"``/``"skipped"``),
    or None for a plain pass, so the caller can tally the testsuite's own
    counters from the testcases it actually emits.
    """
    passed = group_stats.get("pass", 0)
    failed = group_stats.get("fail", 0)
    errored = group_stats.get("error", 0)
    skipped = group_stats.get("skipped", 0)
    detail = (
        f"PASS={passed} FAIL={failed} ERROR={errored} SKIPPED={skipped} "
        f"pass_rate={group_stats.get('pass_rate', 0.0):.2f}%"
    )
    if errored:
        ET.SubElement(case, "error", message=detail).text = detail
        return "error"
    if failed:
        ET.SubElement(case, "failure", message=detail).text = detail
        return "failure"
    if skipped and not passed:
        # Every evaluation in this group was SKIPPED - without this, the
        # testcase has no failure/error child and renders as a silent pass.
        ET.SubElement(case, "skipped", message=detail).text = detail
        return "skipped"
    return None


def build_junit(stats: dict[str, Any], breaches: list[str]) -> ET.ElementTree:
    """Render the aggregated statistics as minimal JUnit XML.

    One testcase per conversation and per tag, so a score drop is attributed
    to a specific component rather than reported as "something got worse".
    The by_conversation/by_tag testcases are groupings of the same results at
    different granularity, not a partition of TOTAL individual metric
    evaluations - a tag covering several conversations, or a conversation
    with several tags, is normal. ``tests``/``failures``/``errors``/
    ``skipped`` on the ``<testsuite>`` therefore count the ``<testcase>``
    elements actually emitted below, not TOTAL - GitLab's report widget
    counts elements, so attributes that disagreed with them would simply be
    ignored.
    """
    cases: list[ET.Element] = []
    failures = errors = skipped = 0

    for group in ("by_conversation", "by_tag"):
        for name, group_stats in (stats.get(group) or {}).items():
            case = ET.Element(
                "testcase",
                classname=group.removeprefix("by_"),
                name=str(name),
            )
            outcome = _add_group_result(case, group_stats)
            if outcome == "error":
                errors += 1
            elif outcome == "failure":
                failures += 1
            elif outcome == "skipped":
                skipped += 1
            cases.append(case)

    if breaches:
        gate = ET.Element("testcase", classname="gate", name="thresholds")
        text = "\n".join(breaches)
        ET.SubElement(gate, "failure", message="Threshold breach").text = text
        cases.append(gate)
        failures += 1

    suites = ET.Element("testsuites")
    suite = ET.SubElement(
        suites,
        "testsuite",
        name="lightspeed-eval",
        tests=str(len(cases)),
        failures=str(failures),
        errors=str(errors),
        skipped=str(skipped),
    )
    suite.extend(cases)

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
            f"| {group.get('error', 0)} | {group.get('pass_rate', 0.0):.2f}% |"
        )
    lines.append("")
    return lines


def build_markdown(
    stats: dict[str, Any], breaches: list[str], report_only: bool = False
) -> str:
    """Build the merge request comment body.

    ``report_only`` must reflect the actual ``--report-only`` flag so an
    Observe-stage breach (the default, non-blocking stage)
    renders as a warning rather than the same "❌ FAILED" verdict a real,
    merge-blocking failure gets. Without it, every Observe-stage comment
    looks identical to an Enforce-stage one on an MR that isn't actually at
    risk, and teams learn to ignore it.
    """
    overall = stats["overall"]
    if not breaches:
        verdict = "✅ PASSED"
    elif report_only:
        verdict = "⚠️ Below threshold (report-only - not blocking)"
    else:
        verdict = "❌ FAILED"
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
        f"| PASS | {overall.get('PASS', 0)} | {overall.get('pass_rate', 0.0):.2f}% |",
        f"| FAIL | {overall.get('FAIL', 0)} | {overall.get('fail_rate', 0.0):.2f}% |",
        f"| ERROR | {overall.get('ERROR', 0)} | {overall.get('error_rate', 0.0):.2f}% |",
        f"| SKIPPED | {overall.get('SKIPPED', 0)} "
        f"| {overall.get('skipped_rate', 0.0):.2f}% |",
        f"| Total tokens | {overall.get('total_tokens', 0)} | - |",
        "",
    ]

    lines += _group_table("By metric", "Metric", stats.get("by_metric") or {})
    lines += _group_table("By tag", "Tag", stats.get("by_tag") or {})

    job_url = os.environ.get("CI_JOB_URL")
    if job_url:
        lines.append(f"[Full report artifacts]({job_url}/artifacts/browse)")
    return "\n".join(lines)


def _comment_marker() -> str:
    """Return this job's MR-comment marker, scoped by CI_JOB_NAME.

    A bare marker would match a note posted by any job on the MR, including
    a second eval job (e.g. a future full-dataset run) if one is ever drafted
    alongside this one. Scoping by job name now is cheap and avoids that
    collision later; falls back to a fixed name outside CI (e.g. local
    testing), where CI_JOB_NAME isn't set.
    """
    job_name = os.environ.get("CI_JOB_NAME", "lightspeed-eval-gate")
    return f"<!-- lightspeed-eval-gate:{job_name} -->"


def _find_existing_note(base_url: str, token: str, marker: str) -> Optional[int]:
    """Return the id of a prior lightspeed-eval note on this MR, or None.

    Only looks at the newest 100 notes (``per_page=100``, newest first) -
    enough to find our own marker on MRs with a normal comment volume. This
    is a dedup heuristic, not a complete paginated listing.
    """
    url = f"{base_url}?per_page=100&order_by=created_at&sort=desc"
    request = urllib.request.Request(url, headers={"PRIVATE-TOKEN": token})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            notes = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"NOTE: could not list MR notes: {exc}", file=sys.stderr)
        return None
    for note in notes:
        if marker in note.get("body", ""):
            return note.get("id")
    return None


def post_mr_comment(body: str) -> None:
    """Post or update the lightspeed-eval summary note on the merge request.

    Every push to an MR re-runs this job, so the note is updated in place
    (found via this job's marker, see `_comment_marker`) rather than appended
    as a new comment each time - otherwise a long-lived MR accumulates one
    full table per push.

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
    base_url = f"{api_url}/projects/{project_id}/merge_requests/{mr_iid}/notes"
    if not base_url.startswith("https://"):
        print(f"NOTE: refusing non-https API URL {api_url}.", file=sys.stderr)
        return

    marker = _comment_marker()
    body = f"{marker}\n{body}"
    note_id = _find_existing_note(base_url, token, marker)

    try:
        if note_id:
            status = _send_note(f"{base_url}/{note_id}", token, body, "PUT")
            print(f"Updated MR comment (HTTP {status}).")
        else:
            status = _send_note(base_url, token, body, "POST")
            print(f"Posted MR comment (HTTP {status}).")
    except urllib.error.HTTPError as exc:
        if note_id and exc.code in (403, 404):
            # The matched note can't be edited by this token (rotated token,
            # a different bot account posted it) - fall back to a new
            # comment rather than silently dropping it, which would be worse
            # than the duplicate-comment behavior the update logic replaced.
            print(
                f"NOTE: could not update note {note_id} (HTTP {exc.code}); "
                "posting a new comment instead.",
                file=sys.stderr,
            )
            try:
                status = _send_note(base_url, token, body, "POST")
                print(f"Posted MR comment (HTTP {status}).")
            except (urllib.error.URLError, TimeoutError) as exc2:
                print(f"NOTE: could not post the MR comment: {exc2}", file=sys.stderr)
        else:
            print(f"NOTE: could not post the MR comment: {exc}", file=sys.stderr)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"NOTE: could not post the MR comment: {exc}", file=sys.stderr)


def _send_note(url: str, token: str, body: str, method: str) -> int:
    """POST or PUT a note body, returning the HTTP status code."""
    request = urllib.request.Request(
        url,
        data=json.dumps({"body": body}).encode("utf-8"),
        headers={"PRIVATE-TOKEN": token, "Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path, help="lightspeed-eval --output-dir")
    # Both rates default to None here and are resolved from the environment
    # after parsing (see below), so an unusable $EVAL_* value is reported as
    # an argument error - and only when it is actually used, rather than
    # crashing a run that overrides it on the command line anyway.
    parser.add_argument(
        "--min-pass-rate",
        type=_rate_arg,
        default=None,
        help=(
            "Minimum overall pass rate as a percentage, 0-100 "
            "(default: $EVAL_MIN_PASS_RATE, else 90)."
        ),
    )
    parser.add_argument(
        "--max-error-rate",
        type=_rate_arg,
        default=None,
        help=(
            "Maximum overall error rate as a percentage, 0-100 "
            "(default: $EVAL_MAX_ERROR_RATE, else 15)."
        ),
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
            "putting any merge at risk."
        ),
    )
    args = parser.parse_args(argv)
    if args.min_pass_rate is None:
        args.min_pass_rate = _env_rate(
            "EVAL_MIN_PASS_RATE", DEFAULT_MIN_PASS_RATE, parser
        )
    if args.max_error_rate is None:
        args.max_error_rate = _env_rate(
            "EVAL_MAX_ERROR_RATE", DEFAULT_MAX_ERROR_RATE, parser
        )
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point. Returns 0 when every threshold holds, 1 otherwise."""
    args = parse_args(argv)

    try:
        stats, summary_desc, extra_breaches = load_summary(args.output_dir)
        breaches = extra_breaches + check_thresholds(stats, args)
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Read {summary_desc}")
    markdown = build_markdown(stats, breaches, args.report_only)
    print(markdown)

    if args.junit_out:
        tree = build_junit(stats, breaches)
        ET.indent(tree)
        tree.write(args.junit_out, encoding="utf-8", xml_declaration=True)
        print(f"Wrote {args.junit_out}")

    if args.post_mr_comment:
        post_mr_comment(markdown)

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
