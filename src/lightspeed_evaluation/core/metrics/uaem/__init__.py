"""UAEM metrics, prompt-only architecture (UIEINTEL-698, approach A).

Registers the ``uaem_client`` framework. The metric library ships prompts,
output schemas and pure scoring functions; this package makes the LLM call,
so token tracking, the disk cache, SSL policy and retry config all stay in
the framework.

Requires the ``uaem-poc`` extra, which installs the metric library. The
handler module imports it lazily, so a plain install is unaffected and the
framework simply does not register.
"""

from lightspeed_evaluation.core.metrics.uaem.common import (
    DEFAULT_RAW_SCORE_PATH,
    FRAMEWORK,
    UAEM_METRICS,
    RawScoreSink,
    ScoredMetric,
    build_traces,
    call_json,
    to_lse_score,
)
from lightspeed_evaluation.core.metrics.uaem.metrics import UAEMClientMetrics

__all__ = [
    "DEFAULT_RAW_SCORE_PATH",
    "FRAMEWORK",
    "UAEM_METRICS",
    "RawScoreSink",
    "ScoredMetric",
    "ScoredMetric",
    "ScoredMetric",
    "UAEMClientMetrics",
    "build_traces",
    "call_json",
    "to_lse_score",
]
