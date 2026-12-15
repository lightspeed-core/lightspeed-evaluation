"""Tests for gate_eval_results.py.

Not part of the framework's own test suite (`make test` only runs
`tests/`, see SKILL.md) - this script ships to a target repo's
`scripts/ci/`, not into `lightspeed_evaluation` itself. Run directly:

    uv run pytest .claude/skills/eval-gitlab-ci/scripts/test_gate_eval_results.py
"""

import argparse
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "gate_eval_results", Path(__file__).parent / "gate_eval_results.py"
)
gate_eval_results = importlib.util.module_from_spec(_SPEC)
sys.modules["gate_eval_results"] = gate_eval_results
_SPEC.loader.exec_module(gate_eval_results)

GateError = gate_eval_results.GateError


# --- threshold parsing: env defaults and CLI overrides --------------------


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, 90.0),  # unset
        ("", 90.0),  # defined but empty - the crash-in-the-wild case
        ("   ", 90.0),  # whitespace-only
        ("12.5", 12.5),
        ("0", 0.0),  # valid edge
        ("100", 100.0),  # valid edge
    ],
)
def test_min_pass_rate_from_env(monkeypatch, env_value, expected):
    monkeypatch.delenv("EVAL_MIN_PASS_RATE", raising=False)
    if env_value is not None:
        monkeypatch.setenv("EVAL_MIN_PASS_RATE", env_value)
    args = gate_eval_results.parse_args(["out"])
    assert args.min_pass_rate == expected


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "-1", "101", "abc"])
def test_invalid_env_threshold_is_an_argument_error(monkeypatch, bad):
    monkeypatch.setenv("EVAL_MIN_PASS_RATE", bad)
    with pytest.raises(SystemExit):
        gate_eval_results.parse_args(["out"])


@pytest.mark.parametrize("bad", ["nan", "inf", "-1", "101", "abc"])
def test_invalid_cli_threshold_is_an_argument_error(monkeypatch, bad):
    monkeypatch.delenv("EVAL_MAX_ERROR_RATE", raising=False)
    with pytest.raises(SystemExit):
        gate_eval_results.parse_args(["out", "--max-error-rate", bad])


def test_cli_override_wins_over_an_invalid_env_value(monkeypatch):
    # An unusable variable must not block a run that overrides it anyway.
    monkeypatch.setenv("EVAL_MIN_PASS_RATE", "not-a-number")
    args = gate_eval_results.parse_args(["out", "--min-pass-rate", "75"])
    assert args.min_pass_rate == 75.0


def test_cli_override_wins_over_a_valid_env_value(monkeypatch):
    monkeypatch.setenv("EVAL_MAX_ERROR_RATE", "10")
    args = gate_eval_results.parse_args(["out", "--max-error-rate", "3"])
    assert args.max_error_rate == 3.0


# --- _sum_counts / _merge_overall / _merge_groups -----------------------


def test_merge_overall_sums_and_derives_rates():
    merged = gate_eval_results._merge_overall(
        [
            {"PASS": 8, "FAIL": 1, "ERROR": 1, "SKIPPED": 0, "total_tokens": 100},
            {"PASS": 9, "FAIL": 0, "ERROR": 0, "SKIPPED": 1, "total_tokens": 50},
        ]
    )
    assert merged["TOTAL"] == 20
    assert merged["PASS"] == 17
    assert merged["pass_rate"] == pytest.approx(85.0)
    assert merged["error_rate"] == pytest.approx(5.0)
    assert merged["total_tokens"] == 150


def test_merge_overall_empty_is_zero_total_not_a_crash():
    merged = gate_eval_results._merge_overall([])
    assert merged["TOTAL"] == 0
    assert merged["pass_rate"] == 0.0


def test_merge_groups_combines_same_named_groups_across_runs():
    merged = gate_eval_results._merge_groups(
        [
            {"correctness": {"pass": 3, "fail": 1, "error": 0, "skipped": 0}},
            {"correctness": {"pass": 4, "fail": 0, "error": 0, "skipped": 0}},
            {"relevance": {"pass": 2, "fail": 0, "error": 0, "skipped": 0}},
        ]
    )
    assert set(merged) == {"correctness", "relevance"}
    assert merged["correctness"]["pass"] == 7
    assert merged["correctness"]["pass_rate"] == pytest.approx(87.5)
    assert merged["relevance"]["pass_rate"] == pytest.approx(100.0)


# --- check_thresholds -----------------------------------------------------


def _args(**overrides):
    defaults = dict(min_pass_rate=90.0, max_error_rate=15.0, min_evaluations=1)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_check_thresholds_no_evaluations_is_a_breach():
    stats = {"overall": {"TOTAL": 0}}
    breaches = gate_eval_results.check_thresholds(stats, _args())
    assert breaches == ["No evaluations ran (TOTAL=0) - treating as a failure."]


def test_check_thresholds_passes_when_within_bounds():
    stats = {"overall": {"TOTAL": 100, "pass_rate": 95.0, "error_rate": 2.0}}
    assert gate_eval_results.check_thresholds(stats, _args()) == []


def test_check_thresholds_flags_low_pass_rate_and_high_error_rate():
    stats = {"overall": {"TOTAL": 100, "pass_rate": 50.0, "error_rate": 30.0}}
    breaches = gate_eval_results.check_thresholds(stats, _args())
    assert len(breaches) == 2
    assert "Pass rate" in breaches[0]
    assert "Error rate" in breaches[1]


def test_check_thresholds_flags_small_sample_size():
    stats = {"overall": {"TOTAL": 3, "pass_rate": 100.0, "error_rate": 0.0}}
    breaches = gate_eval_results.check_thresholds(stats, _args(min_evaluations=10))
    assert any("Sample size" in b for b in breaches)


# --- load_summary: nested runs, including a partial crash -----------------


def _write_summary(path: Path, overall: dict) -> None:
    path.write_text(json.dumps({"summary_stats": {"overall": overall}}))


def test_load_summary_merges_nested_runs(tmp_path):
    base = tmp_path / "eval_20260101_000000"
    for i in range(2):
        run_dir = base / "ls_api" / f"run_{i}"
        run_dir.mkdir(parents=True)
        _write_summary(
            run_dir / "foo_summary.json",
            {"TOTAL": 10, "PASS": 10, "FAIL": 0, "ERROR": 0, "SKIPPED": 0},
        )
    stats, desc, extra_breaches = gate_eval_results.load_summary(tmp_path)
    assert stats["overall"]["TOTAL"] == 20
    assert "2 *_summary.json report(s) merged" in desc
    assert extra_breaches == []


def test_load_summary_reports_a_reportless_run_as_a_breach_not_a_crash(tmp_path):
    base = tmp_path / "eval_20260101_000000"
    ok_run = base / "ls_api" / "run_0"
    ok_run.mkdir(parents=True)
    _write_summary(
        ok_run / "foo_summary.json",
        {"TOTAL": 10, "PASS": 10, "FAIL": 0, "ERROR": 0, "SKIPPED": 0},
    )
    reportless_run = base / "ls_api" / "run_1"
    reportless_run.mkdir(parents=True)  # crash, or an agent with no cases

    stats, desc, extra_breaches = gate_eval_results.load_summary(tmp_path)

    # The survivor's results are still reported, not swallowed.
    assert stats["overall"]["TOTAL"] == 10
    assert "wrote no report" in desc
    assert len(extra_breaches) == 1
    assert "1 of 2 run(s)" in extra_breaches[0]
    # Both causes are named: the artifacts cannot tell them apart.
    assert "crashed" in extra_breaches[0]
    assert "no selected conversation routed to that agent" in extra_breaches[0]


def test_load_summary_no_run_wrote_a_report_is_zero_total_not_an_exception(tmp_path):
    base = tmp_path / "eval_20260101_000000"
    (base / "ls_api" / "run_0").mkdir(parents=True)

    stats, _desc, extra_breaches = gate_eval_results.load_summary(tmp_path)

    assert stats["overall"]["TOTAL"] == 0
    assert len(extra_breaches) == 1


def test_load_summary_flat_report_missing_rate_keys_raises(tmp_path):
    # Simulates upstream schema drift: overall.TOTAL present, pass_rate/
    # error_rate missing. Must fail loud, not silently read as "no breach".
    path = tmp_path / "20260101_000000_summary.json"
    path.write_text(json.dumps({"summary_stats": {"overall": {"TOTAL": 10}}}))
    with pytest.raises(GateError, match="pass_rate, error_rate"):
        gate_eval_results.load_summary(tmp_path)


def test_load_summary_no_report_at_all_raises(tmp_path):
    with pytest.raises(GateError):
        gate_eval_results.load_summary(tmp_path)


# --- build_markdown: report-only must not say FAILED -----------------------


def test_build_markdown_breach_in_report_only_mode_is_not_failed():
    stats = {"overall": {"TOTAL": 10, "pass_rate": 50.0, "error_rate": 0.0}}
    body = gate_eval_results.build_markdown(stats, ["some breach"], report_only=True)
    assert "FAILED" not in body
    assert "report-only" in body


def test_build_markdown_breach_without_report_only_says_failed():
    stats = {"overall": {"TOTAL": 10, "pass_rate": 50.0, "error_rate": 0.0}}
    body = gate_eval_results.build_markdown(stats, ["some breach"], report_only=False)
    assert "❌ FAILED" in body


def test_build_markdown_no_breaches_passes_regardless_of_report_only():
    stats = {"overall": {"TOTAL": 10, "pass_rate": 100.0, "error_rate": 0.0}}
    assert "✅ PASSED" in gate_eval_results.build_markdown(stats, [], report_only=True)
    assert "✅ PASSED" in gate_eval_results.build_markdown(stats, [], report_only=False)


# --- build_junit: testsuite counters match the emitted <testcase>s ---------


def _count_elements(tree: ET.ElementTree) -> dict:
    suite = tree.getroot().find("testsuite")
    cases = suite.findall("testcase")
    return {
        "tests": len(cases),
        "failures": sum(1 for c in cases if c.find("failure") is not None),
        "errors": sum(1 for c in cases if c.find("error") is not None),
        "skipped": sum(1 for c in cases if c.find("skipped") is not None),
    }


def test_build_junit_attributes_match_emitted_testcases_without_breach():
    stats = {
        "overall": {"TOTAL": 5, "PASS": 5, "FAIL": 0, "ERROR": 0, "SKIPPED": 0},
        "by_conversation": {
            "conv_1": {"pass": 1, "fail": 0, "error": 0, "skipped": 0},
            "conv_2": {"pass": 0, "fail": 1, "error": 0, "skipped": 0},
        },
        "by_tag": {
            "tag_a": {"pass": 0, "fail": 0, "error": 1, "skipped": 0},
        },
    }
    tree = gate_eval_results.build_junit(stats, breaches=[])
    suite = tree.getroot().find("testsuite")
    counts = _count_elements(tree)
    assert suite.get("tests") == str(counts["tests"]) == "3"
    assert suite.get("failures") == str(counts["failures"]) == "1"
    assert suite.get("errors") == str(counts["errors"]) == "1"
    assert suite.get("skipped") == str(counts["skipped"]) == "0"


def test_build_junit_gate_breach_adds_its_own_failing_testcase():
    stats = {"overall": {"TOTAL": 1, "PASS": 1, "FAIL": 0, "ERROR": 0, "SKIPPED": 0}}
    tree = gate_eval_results.build_junit(stats, breaches=["pass rate too low"])
    suite = tree.getroot().find("testsuite")
    counts = _count_elements(tree)
    assert suite.get("tests") == str(counts["tests"]) == "1"
    assert suite.get("failures") == str(counts["failures"]) == "1"
    gate_case = suite.find("testcase")
    assert gate_case.get("classname") == "gate"


# --- _comment_marker / post_mr_comment early-exit paths --------------------


def test_comment_marker_scoped_by_job_name(monkeypatch):
    monkeypatch.setenv("CI_JOB_NAME", "evaluate-mr")
    assert (
        gate_eval_results._comment_marker()
        == "<!-- lightspeed-eval-gate:evaluate-mr -->"
    )


def test_post_mr_comment_skips_without_token(monkeypatch, capsys):
    monkeypatch.delenv(gate_eval_results.GITLAB_TOKEN_ENV, raising=False)
    gate_eval_results.post_mr_comment("body")
    assert "skipping the MR comment" in capsys.readouterr().err


def test_post_mr_comment_skips_outside_merge_request_pipeline(monkeypatch, capsys):
    monkeypatch.setenv(gate_eval_results.GITLAB_TOKEN_ENV, "token")
    monkeypatch.delenv("CI_MERGE_REQUEST_IID", raising=False)
    gate_eval_results.post_mr_comment("body")
    assert "not a merge request pipeline" in capsys.readouterr().err
