"""Curate reconciliation algorithm.

Reconciles the evaluation result (``eval``: pass/fail) with per-turn signals into
a bucket, agreeing/disagreeing signal counts, and a review flag. Signals arrive
already interpreted, each carrying ``polarity`` / ``type`` from ingest time.

Rules:
  * ``eval`` is the claim: ``pass`` = good (positive), ``fail`` = bad (negative).
  * A signal *agrees* if its polarity matches the eval direction, *disagrees* if
    opposite; neutral signals are ignored (absent).
  * Bucket: any disagreement -> ``edge``; no agreeing signal -> ``unconfirmed``;
    otherwise ``positive`` (eval pass) / ``negative`` (eval fail).
  * Each label carries the counts of agreeing and disagreeing signals: a positive
    with ``agreeing=2`` is corroborated by two independent signals; an edge
    reports how many agree vs. disagree.
  * Every ``edge`` needs human review.
  * Optional overrides (from curate.yaml) win over the algorithm.
"""

from dataclasses import dataclass
from typing import Any, Literal, Optional

from lightspeed_evaluation.core.ingestion.config import Bucket, OverrideSpec

# Evaluation result for a turn (aggregated across its metrics).
Eval = Literal["pass", "fail"]


@dataclass(frozen=True)
class CurateLabel:
    """Result of reconciling one turn."""

    bucket: Bucket
    agreeing: int  # number of signals agreeing with the eval verdict
    disagreeing: int  # number of signals disagreeing with the eval verdict
    needs_review: bool  # True for every edge (or as pinned by an override)
    reason: str  # auto-generated, intuitive explanation of why this bucket
    note: str  # free/override annotation (empty unless pinned by an override)


def _polarity(signal: Any) -> str:
    """Return a signal's polarity (positive/negative/neutral); neutral if unusable."""
    if isinstance(signal, dict):
        return signal.get("polarity", "neutral")
    # Raw scalar signal (no interpretation available) -> ignored.
    return "neutral"


def _signal_raw_value(signal: Any) -> Any:
    """Return the raw value of a signal (enriched dict or scalar)."""
    if isinstance(signal, dict):
        return signal.get("value")
    return signal


def _name_val(name: str, signal: Any) -> str:
    """Compact ``name=value`` for a signal, e.g. ``exit_reason=escalated``."""
    return f"{name}={_signal_raw_value(signal)}"


@dataclass
class _Tally:
    """Signals split by how they vote relative to the eval verdict."""

    agreeing: list[str]
    disagreeing: list[str]
    neutral: list[str]


def _tally(eval_result: Eval, signals: dict[str, Any]) -> _Tally:
    """Split signals into agreeing / disagreeing / neutral by polarity.

    A signal agrees if its polarity matches the eval direction, disagrees if it is
    the opposite polarity, and is neutral otherwise.
    """
    eval_polarity = "positive" if eval_result == "pass" else "negative"
    t = _Tally([], [], [])
    for name, signal in signals.items():
        polarity = _polarity(signal)
        if polarity not in ("positive", "negative"):
            t.neutral.append(_name_val(name, signal))
        elif polarity == eval_polarity:
            t.agreeing.append(_name_val(name, signal))
        else:
            t.disagreeing.append(_name_val(name, signal))
    return t


def _fmt_num(value: Any) -> str:
    """Format a score/threshold compactly; fall back to str for non-numerics."""
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _metric_basis(name: str, info: dict[str, Any]) -> str:
    """Render one deciding metric with its score and threshold.

    Example: ``ragas:response_relevancy=0.19 (threshold 0.80)``.
    """
    label = name
    score = info.get("score")
    if score is not None and score != "":
        label += f"={_fmt_num(score)}"
    threshold = info.get("threshold")
    if threshold is not None and threshold != "":
        label += f" (threshold {_fmt_num(threshold)})"
    return label


def _eval_phrase(
    eval_result: Eval, metric_results: Optional[dict[str, dict[str, Any]]]
) -> str:
    """Lead clause of the reason: name the deciding metrics with their basis.

    With per-metric results, name the metrics that failed (eval ``fail``) or
    passed (eval ``pass``), each with its score and threshold, so a reviewer sees
    the basis for the verdict. Falls back to a plain good/bad verdict when the
    per-metric breakdown is not supplied.
    """
    verdict = "good" if eval_result == "pass" else "bad"
    if metric_results:
        wanted = "FAIL" if eval_result == "fail" else "PASS"
        named = sorted(
            _metric_basis(metric, info)
            for metric, info in metric_results.items()
            if str(info.get("result")).upper() == wanted
        )
        if named:
            action = "failed" if eval_result == "fail" else "passed"
            return f"Metric(s) {action}: {'; '.join(named)}"
    return f"Eval rated this turn {verdict}"


def _reconcile(
    eval_result: Eval,
    signals: dict[str, Any],
    metric_results: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[Bucket, int, int, str]:
    """Combine eval + signal votes into (bucket, agreeing, disagreeing, reason).

    ``agreeing``/``disagreeing`` are counts of signals (not weighted).
    """
    opposite = "negative" if eval_result == "pass" else "positive"
    phrase = _eval_phrase(eval_result, metric_results)
    t = _tally(eval_result, signals)
    agree, disagree = len(t.agreeing), len(t.disagreeing)

    if t.disagreeing:
        verb = "indicates" if disagree == 1 else "indicate"
        reason = f"{phrase}, but {', '.join(t.disagreeing)} {verb} a {opposite} outcome"
        if t.agreeing:
            reason += f" (while {', '.join(t.agreeing)} agree with eval)"
        return "edge", agree, disagree, reason
    if not t.agreeing:
        seen = (
            f"; only neutral signals: {', '.join(t.neutral)}"
            if t.neutral
            else "; no signals present"
        )
        return "unconfirmed", 0, 0, f"{phrase}, no signal confirms it{seen}"
    bucket: Bucket = "positive" if eval_result == "pass" else "negative"
    reason = f"{phrase}, confirmed by {', '.join(t.agreeing)}"
    return bucket, agree, disagree, reason


def _override_matches(
    override: OverrideSpec, eval_result: Eval, signals: dict[str, Any]
) -> bool:
    """True if every key in the override's match applies to this turn."""
    for key, expected in override.match.items():
        if key == "eval":
            if eval_result != expected:
                return False
            continue
        if str(_signal_raw_value(signals.get(key))) != str(expected):
            return False
    return True


def _apply_override(label: CurateLabel, override: OverrideSpec) -> CurateLabel:
    """Return a label with the override's fields applied over the computed one."""
    bucket = override.bucket or label.bucket
    review = override.review if override.review is not None else (bucket == "edge")
    return CurateLabel(
        bucket=bucket,
        agreeing=label.agreeing,
        disagreeing=label.disagreeing,
        needs_review=review,
        reason=label.reason,
        note=override.note or label.note,
    )


def classify(
    eval_result: Eval,
    signals: dict[str, Any],
    overrides: Optional[list[OverrideSpec]] = None,
    metric_results: Optional[dict[str, dict[str, Any]]] = None,
) -> CurateLabel:
    """Reconcile a turn's eval result and interpreted signals into a label.

    ``metric_results`` maps metric identifier -> ``{result, score, threshold}`` for
    the turn; when supplied, the reason names the deciding metrics with their score
    and threshold instead of a plain verdict.
    """
    bucket, agreeing, disagreeing, reason = _reconcile(
        eval_result, signals, metric_results
    )
    label = CurateLabel(
        bucket=bucket,
        agreeing=agreeing,
        disagreeing=disagreeing,
        needs_review=(bucket == "edge"),
        reason=reason,
        note="",
    )
    for override in overrides or []:
        if _override_matches(override, eval_result, signals):
            return _apply_override(label, override)
    return label


def eval_from_results(results: list[str]) -> Optional[Eval]:
    """Aggregate a turn's per-metric result statuses into one eval result.

    Returns ``fail`` if any metric failed, ``pass`` if at least one passed and
    none failed, and ``None`` when there is no usable result (only ERROR or
    SKIPPED), in which case the turn cannot be bucketed.
    """
    statuses = {s.upper() for s in results}
    if "FAIL" in statuses:
        return "fail"
    if "PASS" in statuses:
        return "pass"
    return None
