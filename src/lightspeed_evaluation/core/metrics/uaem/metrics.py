"""UAEM metrics handler, prompt-only architecture (UIEINTEL-698, approach A).

The metric library (``client_side``) ships prompts, output schemas and pure
scoring functions and holds no client of its own; this handler owns the LLM
call, exactly as ``CustomMetrics`` does. Everything either side of the call
— render, parse, score the trace, aggregate, normalize, threshold — is a
pure function the library supplies, so none of it is reimplemented here.

The handler is **stateless with respect to the judge**: a judge panel needs
no special handling beyond building one handler per judge.
"""

import logging
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from lightspeed_evaluation.core.llm.custom import BaseCustomLLM
from lightspeed_evaluation.core.llm.manager import LLMManager
from lightspeed_evaluation.core.metrics.uaem.common import (
    FRAMEWORK,
    build_traces,
    call_judge,
    format_pass_condition,
)
from lightspeed_evaluation.core.models import EvaluationScope, ScoredMetric
from lightspeed_evaluation.core.system.exceptions import LLMError

if TYPE_CHECKING:
    from client_side import PromptSpec

logger = logging.getLogger(__name__)


class UAEMClientMetrics:  # pylint: disable=too-few-public-methods
    """Prompt-only UAEM metrics, run through the managed judge client."""

    def __init__(self, llm_manager: LLMManager) -> None:
        """Initialize with an LLM manager.

        Args:
            llm_manager: Pre-configured LLMManager with validated parameters.

        Raises:
            ImportError: If the uaem-client-side-poc extra is not installed.
        """
        # Imported lazily: client_side ships with the uaem-client-side-poc extra only.
        from client_side import (  # pylint: disable=import-outside-toplevel
            get_spec,
            list_specs,
        )

        self._get_spec = get_spec
        self.llm = BaseCustomLLM(
            llm_manager.get_model_name(), llm_manager.get_llm_params()
        )
        self.supported_metrics = list_specs()

        logger.info("UAEM client-side metrics initialized: %s", self.llm.model_name)

    def evaluate(
        self, metric_name: str, conv_data: Any, scope: EvaluationScope
    ) -> ScoredMetric:
        """Evaluate one prompt-only UAEM metric.

        Args:
            metric_name: Metric name within the uaem_client framework.
            conv_data: Conversation data for the evaluation.
            scope: Turn or conversation context.

        Returns:
            The result on both scales; ``score`` is None when the metric
            cannot run.
        """
        if metric_name not in self.supported_metrics:
            return ScoredMetric(reason=f"Unsupported {FRAMEWORK} metric: {metric_name}")

        spec: "PromptSpec" = self._get_spec(metric_name)
        traces = build_traces(conv_data, scope)
        if not traces:
            return ScoredMetric(reason="No usable query/response pairs for this metric")

        try:
            per_trace = [
                spec.score_trace(
                    call_judge(
                        self.llm,
                        system_prompt=spec.system_prompt,
                        user_prompt=spec.render(**trace),
                        output_model=spec.output_model,
                        parse=spec.parse,
                    ),
                    **trace,
                )
                for trace in traces
            ]
        except (LLMError, ValidationError, ValueError) as exc:
            return ScoredMetric(reason=f"{metric_name} failed: {exc}")

        # The library states its own result on both scales, and owns the
        # native -> [0, 1] transform: the rollup applies the same shape at
        # the indicator level, so a second copy of it here would land it
        # twice.
        scored = spec.score(per_trace)
        if scored.score is None or scored.raw_score is None:
            return ScoredMetric(
                reason=scored.reason or f"{metric_name} returned a null score"
            )

        return ScoredMetric(
            score=scored.score,
            reason=(
                f"{scored.reason} "
                f"(reported as {scored.score:.4f} on the [0, 1] scale)"
            ),
            raw_score=scored.raw_score,
            score_min=scored.score_min,
            score_max=scored.score_max,
            pass_condition=format_pass_condition(scored.pass_condition),
        )
