"""Curate splitter: reconcile eval results with signals into dataset splits.

The splitter post-processes an existing evaluation run. It reads a results summary
JSON (``*_summary.json``) for the per-turn pass/fail verdict and the per-turn
``signals`` carried onto each result. An evaluation-data YAML may be supplied as a
fallback source of signals and turn content for results that predate
signal-carrying runs.

It applies the internal rule table
(:mod:`lightspeed_evaluation.core.curate.rule_table`) per turn and writes one
evaluation-data YAML per bucket (positive / negative / edge / unconfirmed) plus a
summary report.
"""

import json
import logging
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import yaml

from lightspeed_evaluation.core.curate.rule_table import (
    CurateLabel,
    classify,
    eval_from_results,
)
from lightspeed_evaluation.core.ingestion.config import (
    CurateConfig,
    OverrideSpec,
    load_curate_config,
)

logger = logging.getLogger(__name__)

BUCKETS = ("positive", "negative", "edge", "unconfirmed")


ResultKey = tuple[str, Optional[str]]


def _resolve_result(
    row: dict[str, Any], thresholds: dict[str, float]
) -> tuple[str, Any]:
    """Return ``(result, threshold)`` for a result row.

    When the metric has a curate-time threshold override, re-derive PASS/FAIL from
    the stored score (higher is better: PASS when ``score >= threshold``). ERROR
    rows and rows without a usable score are left unchanged, so thresholds can be
    swept at curate time without re-running the eval.
    """
    result = row["result"]
    threshold = row.get("threshold")
    metric_id = row.get("metric_identifier")
    if metric_id in thresholds:
        threshold = thresholds[metric_id]
        score = row.get("score")
        if result.upper() != "ERROR" and score is not None and score != "":
            try:
                result = "PASS" if float(score) >= float(threshold) else "FAIL"
            except (TypeError, ValueError):
                pass
    return result, threshold


def _load_results(
    results_path: str, thresholds: dict[str, float]
) -> dict[ResultKey, dict[str, Any]]:
    """Load a results summary JSON, grouping per turn.

    Returns ``(conversation_group_id, turn_id) -> {statuses, metrics, signals,
    query, response}``, accumulating one entry per turn across its metric rows.
    ``metrics`` maps each metric identifier to ``{result, score, threshold}``.
    """
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", data) if isinstance(data, dict) else data
    grouped: dict[ResultKey, dict[str, Any]] = {}
    for r in results:
        turn_id = r.get("turn_id")
        # Conversation-level metrics carry no turn_id; they are not real turns and
        # must not be reconstructed into a dataset bucket.
        if turn_id is None:
            continue
        key = (r["conversation_group_id"], turn_id)
        entry = grouped.setdefault(
            key,
            {
                "statuses": [],
                "metrics": {},
                "signals": None,
                "query": None,
                "response": None,
            },
        )
        result, threshold = _resolve_result(r, thresholds)
        entry["statuses"].append(result)
        metric_id = r.get("metric_identifier")
        if metric_id:
            entry["metrics"][metric_id] = {
                "result": result,
                "score": r.get("score"),
                "threshold": threshold,
            }
        if entry["signals"] is None and r.get("signals"):
            entry["signals"] = r["signals"]
        if entry["query"] is None and r.get("query"):
            entry["query"] = r["query"]
        if entry["response"] is None and r.get("response"):
            entry["response"] = r["response"]
    return grouped


def _load_conversation_results(
    results_path: str, thresholds: dict[str, float]
) -> dict[str, dict[str, Any]]:
    """Load conversation-level metric rows (``turn_id`` is null) per conversation.

    Returns ``conversation_group_id -> {statuses, metrics}`` where ``metrics`` maps
    each conversation-level metric id to ``{result, score, threshold}``. These rows
    are skipped by the per-turn loader; they are the verdict source for
    conversation-level bucketing.
    """
    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", data) if isinstance(data, dict) else data
    grouped: dict[str, dict[str, Any]] = {}
    for r in results:
        if r.get("turn_id") is not None:
            continue
        entry = grouped.setdefault(
            r["conversation_group_id"], {"statuses": [], "metrics": {}}
        )
        result, threshold = _resolve_result(r, thresholds)
        entry["statuses"].append(result)
        metric_id = r.get("metric_identifier")
        if metric_id:
            entry["metrics"][metric_id] = {
                "result": result,
                "score": r.get("score"),
                "threshold": threshold,
            }
    return grouped


def _conversation_signals(
    turn_signal_dicts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-turn signals into one conversation-level set.

    For each signal name, keep the last turn's value that carries polarity (the
    ingest sets polarity per value, so this is config-driven, not value-hardcoded).
    Neutral tails do not erase an earlier outcome; signals that are never
    polarity-bearing are omitted.
    """
    chosen: dict[str, Any] = {}
    for signals in turn_signal_dicts:
        for name, sig in (signals or {}).items():
            if _is_active(sig):
                chosen[name] = sig
    return chosen


def _load_conversations(eval_data_path: str) -> list[dict[str, Any]]:
    """Load the evaluation-data YAML, supporting list and dict formats."""
    with open(eval_data_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data, dict):
        return data.get("conversations", [])
    return data or []


def _conversations_from_results(
    results_map: dict[ResultKey, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct minimal conversations from result rows (no eval-data file)."""
    conversations: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for (conv_id, turn_id), entry in results_map.items():
        if conv_id not in conversations:
            conversations[conv_id] = {"conversation_group_id": conv_id, "turns": []}
            order.append(conv_id)
        turn: dict[str, Any] = {"turn_id": turn_id}
        if entry.get("query"):
            turn["query"] = entry["query"]
        if entry.get("response"):
            turn["response"] = entry["response"]
        conversations[conv_id]["turns"].append(turn)
    return [conversations[c] for c in order]


def _turn_signals(turn: dict[str, Any]) -> dict[str, Any]:
    """Return the signals dict for a turn (empty when absent)."""
    signals = turn.get("signals")
    return signals if isinstance(signals, dict) else {}


def _write_split(
    conversations: list[dict[str, Any]],
    output_dir: Path,
    bucket: str,
) -> int:
    """Write one bucket's conversations to ``<bucket>.yaml``; return turn count."""
    turn_count = sum(len(c["turns"]) for c in conversations)
    path = output_dir / f"{bucket}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            conversations,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            indent=2,
        )
    logger.info(
        "Curate split '%s': %d conversations, %d turns -> %s",
        bucket,
        len(conversations),
        turn_count,
        path,
    )
    return turn_count


def _signal_label(name: str, sig: dict[str, Any]) -> str:
    """Render a signal as ``name=value`` plus its ``type`` when recorded.

    The type (e.g. deterministic / inferred / human) tells a reviewer how far to
    trust this signal when resolving an edge, so it travels with the signal into
    the report. It is omitted when unset to keep neutral-value signals terse.
    """
    label = f"{name}={sig.get('value')}"
    sig_type = sig.get("type")
    return f"{label} [{sig_type}]" if sig_type else label


def _fmt_signals(signals: tuple) -> str:
    """Render a signal set: ``a and b`` for multiple, the value for one, else none."""
    if not signals:
        return "(no signal)"
    return " and ".join(signals)


def _render_coverage(report: dict[str, Any]) -> list[str]:
    """Coverage: how much of the data the run could say something about."""
    cov = report["coverage"]
    level = report.get("level", "turn")
    unit = "conversations" if level == "conversation" else "turns"
    total = cov["scored"] + report["skipped_turns"]
    lines = [f"## Coverage ({level} granularity)", ""]
    lines.append(
        f"- {total} {unit} · {cov['scored']} scored · "
        f"{report['skipped_turns']} skipped (no eval verdict)"
    )
    if cov["signals"]:
        sigs = " · ".join(f"`{n}` {c}" for n, c in cov["signals"].items())
        lines.append(f"- outcome signals present: {sigs}")
        lines.append(
            f"  - {cov['multi_signal']} with 2+ signals · "
            f"{cov['no_signal']} with none (unconfirmed)"
        )
    else:
        lines.append("- no outcome signals present")
    lines.append("")
    return lines


def _render_confirmed(report: dict[str, Any]) -> list[str]:
    """Confirmed buckets grouped by signal set; 2-signal rows read as higher trust."""
    groups = report["confirmed_groups"]
    lines = ["## Confirmed — eval verdict and the signal(s) agree", ""]
    for bucket, verdict in (("positive", "PASS"), ("negative", "FAIL")):
        rows = groups.get(bucket, [])
        total = sum(c for _, c in rows)
        lines.append(f"### {bucket.capitalize()} ({total}) — eval {verdict}")
        if rows:
            lines.append("| signals present on the unit | count |")
            lines.append("|---|---|")
            for sigset, count in rows:
                lines.append(f"| {_fmt_signals(sigset)} | {count} |")
        else:
            lines.append("_None._")
        lines.append("")
    two = sum(
        c
        for bucket in ("positive", "negative")
        for sigset, c in groups.get(bucket, [])
        if len(sigset) >= 2
    )
    if two:
        lines.append(
            f"> {two} corroborated by 2+ independent signals (highest confidence)."
        )
        lines.append("")
    return lines


def _render_review(report: dict[str, Any]) -> list[str]:
    """Needs-review edges grouped by (eval verdict, signal set), most common first."""
    groups = report["review_groups"]
    total = sum(c for _, c in groups)
    lines = [f"## Needs review — eval and signal(s) disagree ({total})", ""]
    if not groups:
        lines.append("_None._")
        lines.append("")
        return lines
    lines.append("| count | eval | signals present | agree / disagree |")
    lines.append("|---|---|---|---|")
    for (eval_desc, sigset, agree, disagree), count in groups:
        lines.append(
            f"| {count} | {eval_desc} | {_fmt_signals(sigset)} "
            f"| {agree} agree / {disagree} disagree |"
        )
    lines.append("")
    lines.append("_Per-unit IDs and evidence in the split YAMLs._")
    lines.append("")
    return lines


def _render_report(report: dict[str, Any]) -> str:
    """Render the curate report as Markdown."""
    lines = ["# Curate report", ""]
    lines.extend(_render_coverage(report))
    lines.extend(_render_confirmed(report))
    lines.extend(_render_review(report))
    unconfirmed = report["bucket_turn_counts"].get("unconfirmed", 0)
    if unconfirmed:
        lines.append(
            f"## Unconfirmed\n\n{unconfirmed} unit(s) have no outcome signal — not "
            "reviewable from signals (not errors)."
        )
        lines.append("")
    return "\n".join(lines)


def _eval_descriptor(
    eval_result: str, metric_results: dict[str, dict[str, Any]]
) -> str:
    """Compact eval summary for grouping: deciding metrics + PASS/FAIL vs threshold.

    Names the metrics that drove the verdict (failed ones for ``fail``, passed for
    ``pass``) with the threshold direction but no per-unit score (scores vary within
    a group and live in the split YAMLs).
    """
    wanted = "FAIL" if eval_result == "fail" else "PASS"
    op = "<" if eval_result == "fail" else ">="
    parts = []
    for metric, info in sorted(metric_results.items()):
        if str(info.get("result", "")).upper() != wanted:
            continue
        threshold = info.get("threshold")
        if threshold in (None, ""):
            parts.append(f"{metric} {wanted}")
        else:
            parts.append(f"{metric} {wanted} ({op} {threshold})")
    return " · ".join(parts) or f"eval {eval_result}"


class _Accumulator:
    """Collects bucketed turns, counts and review items across conversations."""

    def __init__(self) -> None:
        self.split_convs: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKETS}
        self.bucket_stats: dict[str, dict[str, int]] = {
            b: {"total": 0} for b in BUCKETS
        }
        self.needs_review: list[dict[str, Any]] = []
        self.skipped_turns = 0
        # One record per bucketed unit, for coverage + grouped reporting:
        # {bucket, eval (descriptor), signals (sorted "name=value" tuple)}.
        self.records: list[dict[str, Any]] = []

    def record_unit(
        self,
        label: CurateLabel,
        eval_result: str,
        metric_results: dict[str, dict[str, Any]],
        signals: dict[str, Any],
    ) -> None:
        """Capture a bucketed unit for coverage and grouped report sections."""
        self.records.append(
            {
                "bucket": label.bucket,
                "eval": _eval_descriptor(eval_result, metric_results),
                "signals": tuple(
                    sorted(_signal_label(name, sig) for name, sig in signals.items())
                ),
                "agreeing": label.agreeing,
                "disagreeing": label.disagreeing,
            }
        )

    def add_turn(
        self,
        conv_id: str,
        turn: dict[str, Any],
        label: CurateLabel,
        source: str = "none",
    ) -> dict[str, Any]:
        """Record a labelled turn and return its copy with the label embedded.

        ``source`` is the signal provenance recorded on the turn: ``actual`` (the
        turn carried an active signal) or ``none``.
        """
        labelled_turn = deepcopy(turn)
        labelled_turn.setdefault("signals", {})
        curate_label = _label_to_dict(label)
        curate_label["signal_source"] = source
        labelled_turn["signals"]["curate"] = curate_label

        self.bucket_stats[label.bucket]["total"] += 1
        if label.needs_review:
            self.needs_review.append(
                {
                    "conversation_group_id": conv_id,
                    "turn_id": turn.get("turn_id"),
                    "bucket": label.bucket,
                    "disagreeing": label.disagreeing,
                    "reason": label.reason,
                    "note": label.note,
                }
            )
        return labelled_turn

    def add_conversation(
        self, conv: dict[str, Any], bucketed_turns: dict[str, list[dict[str, Any]]]
    ) -> None:
        """Emit one conversation shell per bucket that has turns."""
        for bucket in BUCKETS:
            if bucketed_turns[bucket]:
                conv_copy = {k: deepcopy(v) for k, v in conv.items() if k != "turns"}
                conv_copy["turns"] = bucketed_turns[bucket]
                self.split_convs[bucket].append(conv_copy)

    def add_conversation_unit(self, conv: dict[str, Any], label: CurateLabel) -> None:
        """Emit a whole conversation into one bucket (conversation-level curation).

        The conversation-level label is attached under ``conv['curate']``; all its
        turns ride along unchanged as diagnostic context.
        """
        conv_copy = deepcopy(conv)
        curate_label = _label_to_dict(label)
        curate_label["signal_source"] = "actual"
        conv_copy["curate"] = curate_label
        self.split_convs[label.bucket].append(conv_copy)

        self.bucket_stats[label.bucket]["total"] += 1
        if label.needs_review:
            self.needs_review.append(
                {
                    "conversation_group_id": conv.get("conversation_group_id"),
                    "turn_id": None,
                    "bucket": label.bucket,
                    "disagreeing": label.disagreeing,
                    "reason": label.reason,
                    "note": label.note,
                }
            )


def _resolve_signals(
    turn: dict[str, Any], entry: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """Signals for a turn: prefer those carried on the result, else the turn."""
    if entry and entry.get("signals"):
        return entry["signals"]
    return _turn_signals(turn)


def _is_active(sig: Any) -> bool:
    """True if a signal drives bucketing (non-neutral polarity). Strength is unused."""
    return isinstance(sig, dict) and sig.get("polarity") in ("positive", "negative")


def _active_signals(signals: dict[str, Any]) -> dict[str, Any]:
    """Signals that drive bucketing (non-neutral polarity)."""
    return {name: sig for name, sig in signals.items() if _is_active(sig)}


def _with_result_content(
    turn: dict[str, Any], entry: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """Fill a turn's missing query/response from its result row; YAML content wins."""
    if not entry:
        return turn
    return {
        **turn,
        **{
            k: entry[k]
            for k in ("query", "response")
            if entry.get(k) and not turn.get(k)
        },
    }


def _bucket_conversation(
    conv: dict[str, Any],
    results_map: dict[ResultKey, dict[str, Any]],
    overrides: list[OverrideSpec],
    acc: _Accumulator,
) -> None:
    """Classify every turn of one conversation into buckets on its own signals."""
    conv_id = conv["conversation_group_id"]
    bucketed: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKETS}
    for turn in conv.get("turns", []):
        entry = results_map.get((conv_id, turn.get("turn_id")))
        turn = _with_result_content(turn, entry)
        eval_result = eval_from_results(entry["statuses"]) if entry else None
        if eval_result is None:
            acc.skipped_turns += 1
            continue
        signals = _resolve_signals(turn, entry)
        metric_results = entry.get("metrics", {}) if entry else {}
        label = classify(eval_result, signals, overrides, metric_results)
        active = _active_signals(signals)
        acc.record_unit(label, eval_result, metric_results, active)
        source = "actual" if active else "none"
        bucketed[label.bucket].append(
            acc.add_turn(conv_id, {**turn, "signals": signals}, label, source)
        )
    acc.add_conversation(conv, bucketed)


def _bucket_conversation_level(
    conv: dict[str, Any],
    results_map: dict[ResultKey, dict[str, Any]],
    conv_results: dict[str, dict[str, Any]],
    overrides: list[OverrideSpec],
    acc: _Accumulator,
) -> None:
    """Classify one whole conversation as a single unit (conversation granularity).

    Verdict = aggregated conversation-level metric results (e.g.
    ``deepeval:conversation_completeness``). Signals = each signal's last
    polarity-bearing value across the turns (any signal the ingest defines, e.g.
    ``exit_reason``, ``user_feedback``). Conversations with no conversation-level
    verdict are counted as skipped.
    """
    conv_id = conv["conversation_group_id"]
    entry = conv_results.get(conv_id)
    eval_result = eval_from_results(entry["statuses"]) if entry else None
    if entry is None or eval_result is None:
        acc.skipped_turns += 1
        return
    # Resolve each turn once (result content + result-signal precedence) and emit
    # those same copies, so the saved evidence matches what drove the label.
    turns: list[dict[str, Any]] = []
    for turn in conv.get("turns", []):
        row = results_map.get((conv_id, turn.get("turn_id")))
        turn = _with_result_content(turn, row)
        turns.append({**turn, "signals": _resolve_signals(turn, row)})
    signals = _conversation_signals([turn["signals"] for turn in turns])
    label = classify(eval_result, signals, overrides, entry["metrics"])
    acc.record_unit(label, eval_result, entry["metrics"], signals)
    acc.add_conversation_unit({**conv, "turns": turns}, label)


def _coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-signal presence across bucketed units (for the coverage section)."""
    sig_counts: dict[str, int] = defaultdict(int)
    multi = none = 0
    for rec in records:
        names = {s.split("=", 1)[0] for s in rec["signals"]}
        for name in names:
            sig_counts[name] += 1
        multi += len(names) >= 2
        none += not names
    return {
        "scored": len(records),
        "signals": dict(sorted(sig_counts.items())),
        "multi_signal": multi,
        "no_signal": none,
    }


def _confirmed_groups(records: list[dict[str, Any]]) -> dict[str, list]:
    """positive/negative grouped by exact signal set, 2-signal rows first."""
    groups: dict[str, list] = {}
    for bucket in ("positive", "negative"):
        counts: dict[tuple, int] = defaultdict(int)
        for rec in records:
            if rec["bucket"] == bucket:
                counts[rec["signals"]] += 1
        groups[bucket] = sorted(counts.items(), key=lambda kv: (-len(kv[0]), -kv[1]))
    return groups


def _review_groups(records: list[dict[str, Any]]) -> list:
    """Edge units grouped by (eval, signal set, agree count, disagree count).

    agree/disagree are fixed by (eval, signal set), so keying on them does not
    over-split; it just carries the counts to the renderer. Most common first.
    """
    counts: dict[tuple, int] = defaultdict(int)
    for rec in records:
        if rec["bucket"] == "edge":
            key = (rec["eval"], rec["signals"], rec["agreeing"], rec["disagreeing"])
            counts[key] += 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


def _build_report(
    acc: _Accumulator,
    results_path: str,
    eval_data_path: Optional[str],
    level: str,
) -> dict[str, Any]:
    """Assemble the curate report dict from the accumulator."""
    return {
        "results_path": results_path,
        "eval_data_path": eval_data_path,
        "level": level,
        "bucket_turn_counts": {b: acc.bucket_stats[b]["total"] for b in BUCKETS},
        "skipped_turns": acc.skipped_turns,
        "coverage": _coverage(acc.records),
        "confirmed_groups": _confirmed_groups(acc.records),
        "review_groups": _review_groups(acc.records),
        "needs_review": acc.needs_review,
    }


def _require_turn_rows(
    conversations: list[dict[str, Any]], conv_results: dict[str, dict[str, Any]]
) -> None:
    """Fail when results-only input cannot rebuild conversations with verdicts.

    Without ``--eval-data``, conversations are rebuilt from turn-level rows only,
    so a conversation with only conversation-level rows would be silently dropped.
    """
    known = {c["conversation_group_id"] for c in conversations}
    missing = set(conv_results) - known
    if missing:
        raise ValueError(
            f"{len(missing)} conversation(s) have only conversation-level "
            "results; pass --eval-data so their turns and signals can be loaded"
        )


def curate(
    results_path: str,
    eval_data_path: Optional[str] = None,
    output_dir: str = "output/curate",
    curate_config_path: Optional[str] = None,
    level: str = "turn",
) -> dict[str, Any]:
    """Produce curated dataset splits from an evaluation run.

    Args:
        results_path: Path to the evaluation results summary JSON (carries the
            per-turn eval result and the interpreted signals).
        eval_data_path: Optional evaluation-data YAML; used for richer turn
            content and as a signals fallback. When omitted, turns are
            reconstructed from the result rows.
        output_dir: Directory to write the split YAMLs and report into.
        curate_config_path: Optional curate.yaml holding overrides.
        level: Bucketing granularity -- ``turn`` (per-turn metrics drive per-turn
            buckets) or ``conversation`` (conversation-level metrics drive one
            bucket per conversation, reconciled against its outcome signal).

    Returns:
        The report dict (also written to disk as ``curate_report.md``).
    """
    config = (
        load_curate_config(curate_config_path) if curate_config_path else CurateConfig()
    )
    results_map = _load_results(results_path, config.thresholds)
    conversations = (
        _load_conversations(eval_data_path)
        if eval_data_path
        else _conversations_from_results(results_map)
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    acc = _Accumulator()
    if level == "conversation":
        conv_results = _load_conversation_results(results_path, config.thresholds)
        if not eval_data_path:
            _require_turn_rows(conversations, conv_results)
        for conv in conversations:
            _bucket_conversation_level(
                conv, results_map, conv_results, config.overrides, acc
            )
    else:
        for conv in conversations:
            _bucket_conversation(conv, results_map, config.overrides, acc)

    for bucket in BUCKETS:
        _write_split(acc.split_convs[bucket], out, bucket)

    report = _build_report(acc, results_path, eval_data_path, level)
    (out / "curate_report.md").write_text(_render_report(report), encoding="utf-8")
    logger.info("Curate report written to %s", out / "curate_report.md")

    return report


def _label_to_dict(label: CurateLabel) -> dict[str, Any]:
    """Serialise a CurateLabel for embedding in a turn's signals."""
    return {
        "bucket": label.bucket,
        "agreeing": label.agreeing,
        "disagreeing": label.disagreeing,
        "needs_review": label.needs_review,
        "reason": label.reason,
        "note": label.note,
    }
