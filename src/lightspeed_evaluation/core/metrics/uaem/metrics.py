"""UAEM metrics, prompt-only architecture (UIEINTEL-698, approach A).

The metric library (``client_side``) ships prompts, output schemas and pure
scoring functions and holds no client of its own; this handler owns the LLM
call, exactly as CustomMetrics does.
"""

import logging
from typing import TYPE_CHECKING, Any, Optional

from pydantic import ValidationError

from lightspeed_evaluation.core.llm.custom import BaseCustomLLM
from lightspeed_evaluation.core.llm.manager import LLMManager
from lightspeed_evaluation.core.metrics.uaem.common import (
    FRAMEWORK,
    RawScoreSink,
    ScoredMetric,
    build_traces,
    call_json,
    to_lse_score,
)
from lightspeed_evaluation.core.models import EvaluationScope
from lightspeed_evaluation.core.system.exceptions import LLMError

if TYPE_CHECKING:
    from client_side import PromptSpec

logger = logging.getLogger(__name__)


class UAEMClientMetrics:  # pylint: disable=too-few-public-methods
    """Prompt-only UAEM metrics, run through the managed judge client."""

    def __init__(
        self, llm_manager: LLMManager, raw_sink: Optional[RawScoreSink] = None
    ) -> None:
        """Initialize with an LLM Manager and an optional raw-score sink.

        Args:
            llm_manager: Pre-configured LLMManager with validated parameters.
            raw_sink: Records untransformed scores for the post-run rollup.

        Raises:
            ImportError: If the uaem-poc extra is not installed.
        """
        # Imported lazily: client_side ships with the uaem-poc extra only.
        from client_side import (  # pylint: disable=import-outside-toplevel
            get_spec,
            list_specs,
        )

        self._get_spec = get_spec
        self.llm = BaseCustomLLM(
            llm_manager.get_model_name(), llm_manager.get_llm_params()
        )
        self.supported_metrics = list_specs()
        self.raw_sink = raw_sink

        logger.info("UAEM client-side metrics initialized: %s", self.llm.model_name)

    def evaluate(
        self, metric_name: str, conv_data: Any, scope: EvaluationScope
    ) -> tuple[Optional[float], str]:
        """Evaluate one prompt-only UAEM metric.

        Args:
            metric_name: Metric name within the uaem_client framework.
            conv_data: Conversation data for the evaluation.
            scope: Turn or conversation context.

        Returns:
            A (score, reason) pair; score is None when the metric cannot run.
        """
        if metric_name not in self.supported_metrics:
            return None, f"Unsupported {FRAMEWORK} metric: {metric_name}"

        spec: PromptSpec = self._get_spec(metric_name)
        traces = build_traces(conv_data, scope)
        if not traces:
            return None, "No usable query/response pairs for this metric"

        try:
            per_trace = [
                spec.score_trace(
                    call_json(
                        self.llm,
                        system_prompt=spec.system_prompt,
                        user_prompt=spec.render(**trace),
                        output_model=spec.output_model,
                    ),
                    **trace,
                )
                for trace in traces
            ]
        except (LLMError, ValidationError, ValueError) as exc:
            return None, f"{metric_name} failed: {exc}"

        raw_score = spec.aggregate(per_trace)
        if raw_score is None:
            return None, f"{metric_name}: no scorable traces"

        score = to_lse_score(
            raw_score,
            score_min=spec.metadata.score_min,
            score_max=spec.metadata.score_max,
        )
        if self.raw_sink is not None:
            self.raw_sink.record(
                ScoredMetric(metric_name, raw_score, score), conv_data, scope
            )
        return score, (
            f"{metric_name}={raw_score:.4f} over {len(traces)} trace(s) "
            f"(reported as {score:.4f} on the [0, 1] scale)"
        )
