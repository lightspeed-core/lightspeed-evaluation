"""Registers the ``uaem_client`` metrics framework.

The ``client_side`` metric library ships prompts, output schemas, pure
scoring functions and the result contract; this package makes the LLM
call, so token tracking, the disk cache, SSL policy and retry config all
stay in the framework rather than in the library.

Requires the ``uaem-client-side-poc`` extra, which installs the metric library. The
handler module imports it lazily, so a plain install is unaffected and the
framework simply does not register.
"""

from lightspeed_evaluation.core.metrics.uaem.common import (
    FRAMEWORK,
    UAEM_METRICS,
    build_traces,
    call_judge,
    format_pass_condition,
)
from lightspeed_evaluation.core.metrics.uaem.metrics import UAEMClientMetrics
from lightspeed_evaluation.core.metrics.uaem.rollup import (
    UNKNOWN_AGENT,
    build_rollup_summary,
)

__all__ = [
    "FRAMEWORK",
    "UAEM_METRICS",
    "UNKNOWN_AGENT",
    "UAEMClientMetrics",
    "build_rollup_summary",
    "build_traces",
    "call_judge",
    "format_pass_condition",
]
