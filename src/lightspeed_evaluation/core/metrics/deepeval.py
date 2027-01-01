"""DeepEval metrics evaluation using LLM Manager.

This module provides integration with DeepEval metrics including:
1. Standard DeepEval metrics (conversation completeness, relevancy, knowledge retention)
2. GEval integration for configurable custom evaluation criteria
3. Turn-level DeepEval metrics (answer relevancy, faithfulness, prompt alignment)
"""

import logging
from typing import Any, Optional

import litellm
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ConversationCompletenessMetric,
    FaithfulnessMetric,
    KnowledgeRetentionMetric,
    PromptAlignmentMetric,
    TurnRelevancyMetric,
)
from deepeval.test_case import ConversationalTestCase, LLMTestCase
from deepeval.test_case import Turn as DeepEvalTurn
from litellm.caching.caching import Cache
from litellm.types.caching import LiteLLMCacheType

from lightspeed_evaluation.core.llm.deepeval import DeepEvalLLMManager
from lightspeed_evaluation.core.llm.litellm_patch import litellm_state_lock
from lightspeed_evaluation.core.llm.manager import LLMManager
from lightspeed_evaluation.core.metrics.geval import GEvalHandler
from lightspeed_evaluation.core.metrics.manager import MetricLevel, MetricManager
from lightspeed_evaluation.core.models import EvaluationScope, TurnData

logger = logging.getLogger(__name__)

_FAITHFULNESS_PENALIZE_ID = "deepeval:faithfulness_penalize_ambiguous"


class DeepEvalMetrics:  # pylint: disable=too-few-public-methods
    """Handles DeepEval metrics evaluation using LLM Manager.

    This class provides a unified interface for both standard DeepEval metrics
    and GEval (configurable custom metrics). It shares LLM resources between
    both evaluation types for efficiency.
    """

    def __init__(
        self,
        llm_manager: LLMManager,
        metric_manager: MetricManager,
    ):
        """Initialize with LLM Manager.

        Args:
            llm_manager: Pre-configured LLMManager with validated parameters
            metric_manager: MetricManager for accessing metric metadata
        """
        # litellm.cache is process-global; serialize setup with the shared lock
        # so that concurrent pipelines don't race.
        if llm_manager.get_config().cache_enabled:
            with litellm_state_lock:
                if litellm.cache is None:
                    cache_dir = llm_manager.get_config().cache_dir
                    litellm.cache = Cache(
                        type=LiteLLMCacheType.DISK, disk_cache_dir=cache_dir
                    )

        # Create shared LLM Manager for all DeepEval metrics (standard + GEval)
        self.llm_manager = DeepEvalLLMManager(
            llm_manager.get_model_name(), llm_manager.get_llm_params()
        )

        # Initialize GEval handler with shared LLM manager and metric manager
        self.geval_handler = GEvalHandler(
            deepeval_llm_manager=self.llm_manager,
            metric_manager=metric_manager,
        )

        self.metric_manager = metric_manager
        self.last_verbose_logs: str | None = None

        # Standard DeepEval metrics routing
        self.supported_metrics = {
            "conversation_completeness": self._evaluate_conversation_completeness,
            "conversation_relevancy": self._evaluate_conversation_relevancy,
            "knowledge_retention": self._evaluate_knowledge_retention,
            "answer_relevancy": self._evaluate_answer_relevancy,
            "faithfulness": self._evaluate_faithfulness,
            "faithfulness_penalize_ambiguous": (
                self._evaluate_faithfulness_penalize_ambiguous
            ),
            "prompt_alignment": self._evaluate_prompt_alignment,
        }

    def _build_conversational_test_case(self, conv_data: Any) -> ConversationalTestCase:
        """Build ConversationalTestCase from conversation data."""
        turns = []
        for turn_data in conv_data.turns:
            # Add user turn
            turns.append(DeepEvalTurn(role="user", content=turn_data.query))
            # Add assistant turn
            turns.append(DeepEvalTurn(role="assistant", content=turn_data.response))

        return ConversationalTestCase(turns=turns)

    def _evaluate_metric(self, metric: Any, test_case: Any) -> tuple[float | None, str]:
        """Evaluate and get result."""
        metric.measure(test_case)
        self.llm_manager.flush_deepevals_pending_tasks()

        score = metric.score
        reason = (
            metric.reason
            if hasattr(metric, "reason") and metric.reason
            else f"Score: {score:.2f}" if score is not None else "No score returned"
        )

        # CRITICAL: Warn if score is None (indicates evaluation failure)
        # None scores indicate evaluation failures that need investigation:
        # - Rate limiting (429 errors)
        # - LLM judge returning malformed JSON that fails parsing
        # - Timeout errors from LLM provider
        # - API quota/credits exhausted
        if score is None:
            logger.warning(
                "%s metric returned None score. "
                "This typically indicates LLM judge failure (rate limiting, timeout, "
                "invalid JSON response, or quota exhausted). Reason: %s",
                metric.__class__.__name__,
                reason,
            )

        return score, reason

    def evaluate(
        self,
        metric_name: str,
        conv_data: Any,
        scope: EvaluationScope,
    ) -> tuple[Optional[float], str]:
        """Evaluate a DeepEval metric (standard or GEval).

        This method routes evaluation to either:
        - Standard DeepEval metrics (hardcoded implementations)
        - GEval metrics (configuration-driven custom metrics)

        Args:
            metric_name: Name of metric (for GEval, this should NOT include "geval:" prefix)
            conv_data: Conversation data object
            scope: EvaluationScope containing turn info and conversation flag

        Returns:
            tuple[float | None, str]: Tuple of (score, reason).
                Score is in [0, 1] or None if evaluation failed.
        """
        self.last_verbose_logs = None

        # Route to standard DeepEval metrics
        if metric_name in self.supported_metrics:
            try:
                return self.supported_metrics[metric_name](
                    conv_data, scope.turn_idx, scope.turn_data, scope.is_conversation
                )
            except (ValueError, AttributeError, KeyError) as e:
                return None, f"DeepEval {metric_name} evaluation failed: {str(e)}"

        # Otherwise, assume it's a GEval metric
        normalized_metric_name = (
            metric_name.split(":", 1)[1]
            if metric_name.startswith("geval:")
            else metric_name
        )
        result = self.geval_handler.evaluate(
            metric_name=normalized_metric_name,
            conv_data=conv_data,
            _turn_idx=scope.turn_idx,
            turn_data=scope.turn_data,
            is_conversation=scope.is_conversation,
        )
        self.last_verbose_logs = self.geval_handler.last_verbose_logs
        return result

    def _evaluate_conversation_completeness(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        _turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate conversation completeness."""
        if not is_conversation:
            return None, "Conversation completeness is a conversation-level metric"

        test_case = self._build_conversational_test_case(conv_data)
        metric = ConversationCompletenessMetric(model=self.llm_manager.get_llm())

        return self._evaluate_metric(metric, test_case)

    def _evaluate_conversation_relevancy(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        _turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate conversation relevancy using DeepEval TurnRelevancyMetric."""
        if not is_conversation:
            return None, "Conversation relevancy is a conversation-level metric"

        if not conv_data.turns:
            return None, "No conversation turns available for relevancy evaluation"

        # Use common helper methods
        test_case = self._build_conversational_test_case(conv_data)
        metric = TurnRelevancyMetric(model=self.llm_manager.get_llm())

        return self._evaluate_metric(metric, test_case)

    def _evaluate_knowledge_retention(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        _turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate knowledge retention."""
        if not is_conversation:
            return None, "Knowledge retention is a conversation-level metric"

        if len(conv_data.turns) < 2:
            return None, "Knowledge retention requires at least 2 turns"

        test_case = self._build_conversational_test_case(conv_data)
        metric = KnowledgeRetentionMetric(model=self.llm_manager.get_llm())

        return self._evaluate_metric(metric, test_case)

    # ------------------------------------------------------------------
    # Turn-level metrics
    # ------------------------------------------------------------------

    def _get_metric_options(
        self, metric_identifier: str, conv_data: Any, turn_data: Optional[TurnData]
    ) -> dict[str, Any]:
        """Return merged metric metadata (system defaults + turn overrides)."""
        return (
            self.metric_manager.get_metric_metadata(
                metric_identifier=metric_identifier,
                level=MetricLevel.TURN,
                conv_data=conv_data,
                turn_data=turn_data,
            )
            or {}
        )

    @staticmethod
    def _build_llm_test_case(turn_data: TurnData) -> LLMTestCase:
        """Build a single-turn LLMTestCase from turn data."""
        retrieval_context = [
            ctx.get("content", str(ctx)) if isinstance(ctx, dict) else str(ctx)
            for ctx in turn_data.contexts or []
        ]
        return LLMTestCase(
            input=turn_data.query or "",
            actual_output=turn_data.response or "",
            retrieval_context=retrieval_context or None,
        )

    def _evaluate_answer_relevancy(
        self,
        _conv_data: Any,
        _turn_idx: Optional[int],
        turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate answer relevancy using DeepEval AnswerRelevancyMetric."""
        if is_conversation:
            return None, "Answer relevancy is a turn-level metric"
        if turn_data is None:
            return None, "TurnData is required for answer relevancy"

        metric = AnswerRelevancyMetric(model=self.llm_manager.get_llm())
        return self._evaluate_metric(metric, self._build_llm_test_case(turn_data))

    def _evaluate_faithfulness(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate faithfulness using DeepEval FaithfulnessMetric.

        ``penalize_ambiguous_claims`` (default False) and
        ``truths_extraction_limit`` are read from metric metadata.
        """
        return self._run_faithfulness(
            "deepeval:faithfulness",
            conv_data,
            turn_data,
            is_conversation,
        )

    def _evaluate_faithfulness_penalize_ambiguous(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate DeepEval faithfulness with ambiguous claims penalized.

        Same as ``deepeval:faithfulness`` but ``penalize_ambiguous_claims``
        defaults to True, so both variants can run on the same turn.
        """
        return self._run_faithfulness(
            _FAITHFULNESS_PENALIZE_ID,
            conv_data,
            turn_data,
            is_conversation,
        )

    def _run_faithfulness(
        self,
        metric_identifier: str,
        conv_data: Any,
        turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Shared implementation for the DeepEval faithfulness variants.

        ``penalize_ambiguous_claims`` defaults to True only for the
        ``faithfulness_penalize_ambiguous`` variant; metadata can override it.
        """
        if is_conversation:
            return None, "Faithfulness is a turn-level metric"
        if turn_data is None:
            return None, "TurnData is required for faithfulness"

        options = self._get_metric_options(metric_identifier, conv_data, turn_data)
        default_penalize_ambiguous = metric_identifier == _FAITHFULNESS_PENALIZE_ID
        metric = FaithfulnessMetric(
            model=self.llm_manager.get_llm(),
            penalize_ambiguous_claims=options.get(
                "penalize_ambiguous_claims", default_penalize_ambiguous
            ),
            truths_extraction_limit=options.get("truths_extraction_limit"),
        )
        return self._evaluate_metric(metric, self._build_llm_test_case(turn_data))

    def _evaluate_prompt_alignment(
        self,
        conv_data: Any,
        _turn_idx: Optional[int],
        turn_data: Optional[TurnData],
        is_conversation: bool,
    ) -> tuple[Optional[float], str]:
        """Evaluate prompt alignment using DeepEval PromptAlignmentMetric.

        Requires a non-empty ``prompt_instructions`` list in metric metadata
        (system config or turn_metrics_metadata).
        """
        if is_conversation:
            return None, "Prompt alignment is a turn-level metric"
        if turn_data is None:
            return None, "TurnData is required for prompt alignment"

        options = self._get_metric_options(
            "deepeval:prompt_alignment", conv_data, turn_data
        )
        instructions = options.get("prompt_instructions")
        if not instructions or not isinstance(instructions, list):
            return (
                None,
                "Prompt alignment requires a non-empty 'prompt_instructions' "
                "list in metric metadata",
            )

        metric = PromptAlignmentMetric(
            prompt_instructions=[str(i) for i in instructions],
            model=self.llm_manager.get_llm(),
        )
        return self._evaluate_metric(metric, self._build_llm_test_case(turn_data))
