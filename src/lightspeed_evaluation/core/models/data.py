"""Core data models for evaluation framework."""

import logging
from pathlib import Path
from typing import Annotated, Any, Optional, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from lightspeed_evaluation.core.constants import SUPPORTED_RESULT_STATUSES
from lightspeed_evaluation.core.models.mixins import StreamingMetricsMixin
from lightspeed_evaluation.core.models.utils import normalize_string_list

logger = logging.getLogger(__name__)


def _normalize_tag(v: str | list) -> set[str]:
    """Normalize tag to set[str] for backward compatibility with single string."""
    if isinstance(v, str):
        items: list = [v]
    else:
        items = list(v)
    invalid = [item for item in items if not isinstance(item, str)]
    if invalid:
        raise ValueError(f"tag items must be strings, got: {invalid}")
    result = {item.strip() for item in items if item.strip()}
    if not result:
        raise ValueError("tag must contain at least one non-empty string")
    return result


class ConversationMetadata(BaseModel):
    """Optional user-defined metadata for a conversation group."""

    model_config = ConfigDict(extra="forbid")

    scenario_category: Optional[str] = Field(
        default=None,
        description=(
            "Scenario category (e.g. Core/Happy path,"
            " Edge Case, Negative/Adversarial,"
            " Negative/Ambiguous, Negative/I-dont-know)"
        ),
    )
    use_case: Optional[str] = Field(
        default=None,
        description="System capability (e.g. RAG, Agent/Tools)",
    )
    interaction_type: Optional[str] = Field(
        default=None,
        description="Interaction type (e.g. Single-turn, Multi-turn)",
    )
    topic: Optional[str] = Field(
        default=None,
        description="Domain subject area (e.g. networking, storage)",
    )
    jtbd_reference: Optional[str] = Field(
        default=None, description="Jobs-to-be-done reference (Job/Task)"
    )
    complexity: Optional[str] = Field(
        default=None,
        description="Complexity level (e.g. Simple, Moderate, Complex)",
    )
    data_source: Optional[str] = Field(
        default=None,
        description="Data source (e.g. Human-written, Production log, Synthetic)",
    )
    human_verified: Optional[bool] = Field(
        default=None, description="Whether a domain expert verified this conversation"
    )
    verified_by: Optional[str] = Field(default=None, description="Verifier name or ID")
    persona: Optional[str] = Field(
        default=None,
        description="User persona represented (e.g. developer, admin, beginner)",
    )
    additional_metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Arbitrary key-value pairs for extra metadata"
    )


class DatasetMetadata(BaseModel):
    """Optional user-defined metadata for the entire evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    description: Optional[str] = Field(
        default=None, description="Brief description of the dataset"
    )
    jtbd_source: Optional[str] = Field(
        default=None, description="Jobs-to-be-done source reference"
    )
    team_product: Optional[str] = Field(
        default=None, description="Owning team or product (with contact details)"
    )
    dataset_version: Optional[str] = Field(
        default=None, description="Dataset version for tracking iterations"
    )
    pii_confirmed_removed: Optional[bool] = Field(
        default=None, description="Whether PII has been confirmed removed"
    )
    generation_tools: Optional[list[str]] = Field(
        default=None, description="Tools used for synthetic data generation"
    )
    llms_used: Optional[list[str]] = Field(
        default=None, description="LLMs used in the generation pipeline"
    )
    last_updated: Optional[str] = Field(
        default=None, description="Date the dataset was last updated (e.g. 2025-06-15)"
    )
    additional_metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Arbitrary key-value pairs for extra metadata"
    )


def _validate_and_deduplicate_metrics(
    metrics: list[str], metric_type: str = "metric"
) -> list[str]:
    """Validate format and deduplicate metrics while preserving order."""
    # Validate format first
    for metric in metrics:
        if not metric or ":" not in metric:
            raise ValueError(
                f'{metric_type} "{metric}" must be in format "framework:metric_name"'
            )

    # Deduplicate while preserving order
    seen = set()
    deduplicated = []
    for metric in metrics:
        if metric not in seen:
            deduplicated.append(metric)
            seen.add(metric)
    return deduplicated


class TurnData(StreamingMetricsMixin):
    """Individual turn data within a conversation."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, description="Turn ID (alphanumeric)")
    query: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Query — auto-populated from openshift_agentic_run_spec.request when absent",
    )
    attachments: Optional[list[str]] = Field(
        default=None, min_length=0, description="Attachments"
    )
    extra_request_params: Optional[dict[str, Any]] = Field(
        default=None,
        description="Extra parameters merged into API request payload (overrides system defaults)",
    )
    response: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Actual Response - populated by API if enabled",
    )
    tool_calls: Optional[list[list[dict[str, Any]]]] = Field(
        default=None, description="Actual Tool calls - populated by API if enabled"
    )
    contexts: Optional[list[str]] = Field(
        default=None, min_length=1, description="Contexts"
    )
    expected_contexts: Optional[list[str]] = Field(
        default=None,
        min_length=1,
        description="Expected contexts for retrieval evaluation (ground truth)",
    )
    expected_keywords: Optional[list[list[str]]] = Field(
        default=None,
        description="Expected keywords for keyword evaluation (list of alternatives)",
    )
    expected_response: Optional[str | list[str]] = Field(
        default=None,
        description="Expected response or list of responses for comparison",
    )
    expected_tool_calls: Optional[list[list[list[dict[str, Any]]]]] = Field(
        default=None, description="Expected tool call sequences (with alternatives)"
    )
    expected_intent: Optional[str] = Field(
        default=None, min_length=1, description="Expected intent for intent evaluation"
    )
    expected_outcome: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Expected outcome for OpenShift agentic run evaluation correctness",
    )
    expected_analysis_outcome: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Expected analysis/diagnosis outcome for OpenShift agentic run evaluation",
    )
    expected_execution_outcome: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Expected execution/action outcome for OpenShift agentic run evaluation",
    )
    expected_verification_outcome: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Expected verification outcome for OpenShift agentic run evaluation",
    )
    conversation_id: Optional[str] = Field(
        default=None, description="Conversation ID - populated by API if enabled"
    )

    # Curate signals (consumed by the curate command, ignored by evaluation)
    signals: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Curate signals observed for this turn (e.g. exit_reason, user_feedback). "
            "Set by trace-ingest or manually; not used by metric evaluation."
        ),
    )

    # Token usage tracking
    api_input_tokens: int = Field(
        default=0, ge=0, description="Input tokens used by API call"
    )
    api_output_tokens: int = Field(
        default=0, ge=0, description="Output tokens used by API call"
    )

    # API execution time tracking (per turn)
    agent_latency: float = Field(
        default=0, ge=0, description="API call latency for this turn in seconds"
    )

    # Per-turn metrics support
    turn_metrics: Optional[list[str]] = Field(
        default=None,
        description="Turn-specific metrics to evaluate (overrides system defaults)",
    )
    turn_metrics_metadata: Optional[dict[str, dict[str, Any]]] = Field(
        default=None,
        description="Turn-specific metric configuration (overrides system defaults)",
    )

    # Script execution support
    verify_script: Optional[str | Path] = Field(
        default=None, description="Path to verify script for script-based evaluation"
    )

    # OpenshiftAgenticRun driver fields
    description: Optional[str] = Field(
        default=None, description="Human-readable label for reports"
    )
    openshift_agentic_run_spec: Optional[dict[str, Any]] = Field(
        default=None,
        description="Inline OpenShift agentic run spec for CRD-based agents",
    )
    expected_openshift_agentic_run_status: Optional[dict[str, Any]] = Field(
        default=None,
        description="Expected OpenShift agentic run status for assertion metrics",
    )
    openshift_agentic_run_status: Optional[dict[str, Any]] = Field(
        default=None,
        description="Raw CRD status populated by OpenshiftAgenticRunDriver",
    )
    openshift_agentic_run_results: Optional[dict[str, Any]] = Field(
        default=None,
        description="Structured results from child Result CRs, "
        "populated by OpenshiftAgenticRunAmender",
    )
    openshift_agentic_run_phases: Optional[list[str]] = Field(
        default=None,
        description="Workflow phases that actually executed (e.g. ['analysis', 'execution'])",
    )

    # Set of turn metrics that don't pass the validation to ignore them later
    _invalid_metrics: set[str] = set()

    def add_invalid_metric(self, metric: str) -> None:
        """Add metric to the invalid turn metrics."""
        self._invalid_metrics.add(metric)

    def is_metric_invalid(self, metric: str) -> bool:
        """Returns True if the metric didn't pass the validation."""
        return metric in self._invalid_metrics

    @model_validator(mode="after")
    def populate_query_from_openshift_agentic_run_spec(self) -> "TurnData":
        """Auto-populate query from openshift_agentic_run_spec.request when absent."""
        if self.query is not None:
            return self
        if self.openshift_agentic_run_spec is not None:
            request = self.openshift_agentic_run_spec.get("request")
            if isinstance(request, str) and request.strip():
                self.query = request
                return self
            raise ValueError(
                "openshift_agentic_run_spec must contain a non-empty 'request' "
                "when query is not provided"
            )
        raise ValueError(
            "query is required when openshift_agentic_run_spec is not provided"
        )

    @field_validator("turn_metrics")
    @classmethod
    def validate_turn_metrics(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        """Validate and deduplicate turn-specific metrics."""
        if v is not None:
            v = _validate_and_deduplicate_metrics(v, "Turn metric")
        return v

    @field_validator("expected_response")
    @classmethod
    def validate_expected_response(
        cls, v: Optional[str | list[str]]
    ) -> Optional[str | list[str]]:
        """Validate expected response when provided."""
        if v is None:
            return None

        if isinstance(v, str):
            if not v.strip():
                raise ValueError(
                    "expected_response string cannot be empty or whitespace"
                )
        elif isinstance(v, list):
            if not v:
                raise ValueError("expected_response list cannot be empty")
            for i, response in enumerate(v):
                if not isinstance(response, str):
                    raise ValueError(f"expected_response[{i}] must be a string")
                if not response.strip():
                    raise ValueError(
                        f"expected_response[{i}] cannot be empty or whitespace"
                    )
        else:
            raise ValueError("expected_response must be a string or list of strings")

        return v

    @field_validator("expected_keywords")
    @classmethod
    def validate_expected_keywords(
        cls, v: Optional[list[list[str]]]
    ) -> Optional[list[list[str]]]:
        """Validate expected keywords when provided."""
        if v is None:
            return None

        if not isinstance(v, list):
            raise ValueError("expected_keywords must be a list of lists")

        # Validate each alternative group
        for i, keyword_group in enumerate(v):
            if not isinstance(keyword_group, list):
                raise ValueError(f"expected_keywords[{i}] must be a list of strings")

            if not keyword_group:
                raise ValueError(f"expected_keywords[{i}] cannot be empty")

            for j, keyword in enumerate(keyword_group):
                if not isinstance(keyword, str):
                    raise ValueError(f"expected_keywords[{i}][{j}] must be a string")
                if not keyword.strip():
                    raise ValueError(
                        f"expected_keywords[{i}][{j}] cannot be empty or whitespace"
                    )

        return v

    @field_validator("expected_tool_calls", mode="before")
    @classmethod
    def validate_expected_tool_calls(
        cls, v: Optional[Any]
    ) -> Optional[list[list[list[dict[str, Any]]]]]:
        """Validate expected tool calls when provided.

        Converts single set format to multiple sets format automatically for backward compatibility.

        Input formats:
        1. Single set: [[{tool_name, arguments}, ...], ...] -> Converted to multiple sets
        2. Multiple sets: [[[{tool_name, arguments}, ...], ...], [[...], ...], ...] -> Used as-is

        Output format:
        Multiple sets: [[[{tool_name, arguments}, ...], ...], [[...], ...], ...]
        """
        if v is None:
            return None

        if not isinstance(v, list):
            raise ValueError("Expected tool calls must be a list")

        # Ensure multiple sets format (backward compatibility)
        data = cls._ensure_multiple_sets_format(v)

        # Validate multiple sets format
        return cls._validate_multiple_sets(data)

        # Future backward compatibility removal (minimal changes):
        # 1. Delete: _ensure_multiple_sets_format() and _is_single_set_format()
        # 2. Replace above with: return cls._validate_multiple_sets(v)

    @classmethod
    def _ensure_multiple_sets_format(cls, v: list) -> list[list[list[dict[str, Any]]]]:
        """Ensure data is in multiple sets format (backward compatibility)."""
        # Convert single set format to multiple sets format if needed
        if cls._is_single_set_format(v):
            # Single set: [[tool1, tool2], [tool3]] -> Multiple sets: [[[tool1, tool2], [tool3]]]
            return [v]
        # Already multiple sets: [[[tool1]], [[tool2]]] -> Keep as-is
        return v

    @classmethod
    def _validate_multiple_sets(
        cls, data: list[list[list[dict[str, Any]]]]
    ) -> list[list[list[dict[str, Any]]]]:
        """Validate multiple sets format data."""
        # Reject empty sequences anywhere
        cls._reject_empty_sequences(data)

        # Validate each alternative set
        validated_alternatives = []
        for alternative in data:
            validated_alternative = cls._validate_tool_call_sequences(alternative)
            validated_alternatives.append(validated_alternative)

        # Apply constraints
        cls._validate_empty_set_constraints(validated_alternatives)
        return validated_alternatives

    @classmethod
    def _is_single_set_format(cls, v: list) -> bool:
        """Detect if input is single set format (backward compatibility)."""
        if not v:
            return True  # Empty list is single set format

        # Check first element: if it's a dict, it's single set format
        # If it's a list, it could be multiple sets or single set with sequences
        first_element = v[0]
        if isinstance(first_element, dict):
            return True  # Single set: [tool1, tool2, ...]

        if isinstance(first_element, list):
            if not first_element:
                # Empty list [] - could be single set (empty sequence) or multiple sets (empty alt)
                # Check if there are multiple empty lists (indicates multiple sets format)
                return not (
                    len(v) > 1
                    and all(isinstance(el, list) and len(el) == 0 for el in v)
                )
            # Non-empty list - check what's inside
            return isinstance(
                first_element[0], dict
            )  # dict = single set, list = multiple sets

        return False

    @classmethod
    def _reject_empty_sequences(cls, data: list[list[list[dict[str, Any]]]]) -> None:
        """Reject empty sequences in data."""
        for i, alternative in enumerate(data):
            for j, sequence in enumerate(alternative):
                if isinstance(sequence, list) and len(sequence) == 0:
                    raise ValueError(
                        f"Empty sequence at position {j} in alternative {i} is invalid. "
                        "Use [] for no tools instead."
                    )

    @classmethod
    def _validate_empty_set_constraints(
        cls, result: list[list[list[dict[str, Any]]]]
    ) -> None:
        """Validate that empty alternatives come after primary options (not first or only)."""
        if not result:
            return

        if len(result) == 1 and len(result[0]) == 0:
            raise ValueError(
                "Empty set cannot be the only alternative. "
                "Empty alternatives should represent fallback scenarios, not primary options."
            )

        if len(result) > 1 and len(result[0]) == 0:
            raise ValueError(
                "Empty set cannot be the first alternative. "
                "Empty alternatives should come after primary options."
            )

        # Prevent multiple redundant empty alternatives
        empty_count = sum(1 for alt in result if len(alt) == 0)
        if empty_count > 1:
            raise ValueError(
                f"Found {empty_count} empty alternatives. "
                "Multiple empty alternatives are redundant - use only one as fallback."
            )

    @classmethod
    def _is_sequence_of_sequences(cls, seq: list) -> bool:
        """Check if a sequence contains sequences (not dicts)."""
        return bool(seq) and isinstance(seq[0], list)

    @classmethod
    def _validate_tool_call_sequences(cls, v: Any) -> list[list[dict[str, Any]]]:
        """Validate tool call sequences structure."""
        if not isinstance(v, list):
            raise ValueError("Expected tool calls must be a list of sequences")

        validated_sequences = []
        for i, sequence in enumerate(v):
            if not isinstance(sequence, list):
                raise ValueError(f"Sequence {i} must be a list")

            # Empty sequences are already rejected by _reject_empty_sequences
            tool_calls = []
            for j, tool_call in enumerate(sequence):
                if not isinstance(tool_call, dict):
                    raise ValueError(
                        f"Tool call {j} in sequence {i} must be a dictionary"
                    )

                # Validate required keys
                if "tool_name" not in tool_call:
                    raise ValueError(
                        f"Tool call {j} in sequence {i} missing required 'tool_name' field"
                    )

                if not tool_call["tool_name"]:
                    raise ValueError(
                        f"Tool call {j} in sequence {i} has empty 'tool_name' field"
                    )

                # Ensure arguments field exists (can be empty dict)
                validated_tool_call = {
                    "tool_name": tool_call["tool_name"],
                    "arguments": tool_call.get("arguments", {}),
                }
                # Preserve optional result field for result validation
                if "result" in tool_call:
                    validated_tool_call["result"] = tool_call["result"]
                tool_calls.append(validated_tool_call)

            validated_sequences.append(tool_calls)
        return validated_sequences


class EvaluationData(BaseModel):
    """Complete evaluation data for a conversation group."""

    model_config = ConfigDict(extra="forbid")

    conversation_group_id: str = Field(
        ..., min_length=1, description="Unique conversation group identifier"
    )
    metadata: Optional[ConversationMetadata] = Field(
        default=None,
        description="User-defined metadata for traceability and quality grading",
    )
    description: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional description of the conversation group",
    )
    tag: set[str] = Field(
        default={"eval"},
        min_length=1,
        description="Tag(s) for grouping and filtering conversations",
    )
    skip: bool = Field(
        default=False,
        description="Skip this conversation during evaluation",
    )
    skip_reason: Optional[str] = Field(
        default=None,
        description="Why this conversation is skipped (documentation only)",
    )

    # Conversation-level metrics
    conversation_metrics: Optional[list[str]] = Field(
        default=None, description="Conversation-level metrics to evaluate"
    )

    # Conversation-level metric configuration
    conversation_metrics_metadata: Optional[dict[str, dict[str, Any]]] = Field(
        default=None, description="Conversation-level metric configuration"
    )

    # Conversation turns
    turns: list[TurnData] = Field(
        ..., min_length=1, description="Conversation turns - must have at least one"
    )

    # Script execution support
    setup_script: Optional[str | Path] = Field(
        default=None,
        description="Path to setup script to run before conversation starts",
    )
    cleanup_script: Optional[str | Path] = Field(
        default=None,
        description="Path to cleanup script to run after conversation ends",
    )

    skip_on_failure: Optional[bool] = Field(
        default=None,
        description="Skip remaining turns when a turn evaluation fails (overrides system config)",
    )

    # Agent selection and config override
    agent: Optional[
        Annotated[
            list[str],
            BeforeValidator(lambda v: normalize_string_list(v, "Agent names")),
        ]
    ] = Field(
        default=None,
        min_length=1,
        description="Agent name(s) for this conversation group (overrides agents.default.agent)",
    )

    agent_config: Optional[dict[str, Any]] = Field(
        default=None,
        description="Agent config overrides — flat dict (applies to all) or keyed by agent name",
    )

    # Set of conversation metrics that don't pass the validation to ignore them later
    _invalid_metrics: set[str] = set()

    def add_invalid_metric(self, metric: str) -> None:
        """Add metric to the invalid turn metrics."""
        self._invalid_metrics.add(metric)

    def is_metric_invalid(self, metric: str) -> bool:
        """Returns True if the metric didn't pass the validation."""
        return metric in self._invalid_metrics

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, v: str | list) -> set[str]:
        """Normalize tag to set[str] for backward compatibility with single string."""
        return _normalize_tag(v)

    @field_validator("conversation_metrics")
    @classmethod
    def validate_conversation_metrics(
        cls, v: Optional[list[str]]
    ) -> Optional[list[str]]:
        """Validate and deduplicate conversation metrics."""
        if v is not None:
            v = _validate_and_deduplicate_metrics(v, "Conversation metric")
        return v


class JudgeScore(BaseModel):
    """Model for individual judge evaluation score in a judge panel.

    Used when multiple judges evaluate the same metric, storing per-judge
    details for transparency and analysis.
    """

    judge_id: str = Field(
        ..., min_length=1, description="Judge identifier (model ID from llm_pool)"
    )
    score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Score between 0 and 1"
    )
    raw_score: Optional[float] = Field(
        default=None,
        description="This judge's score on the metric's native scale, when not [0, 1]",
    )
    reason: str = Field(default="", description="Explanation from this judge")
    judge_input_tokens: int = Field(default=0, ge=0, description="Input tokens used")
    judge_output_tokens: int = Field(default=0, ge=0, description="Output tokens used")
    embedding_tokens: int = Field(default=0, ge=0, description="Embedding tokens used")
    verbose_logs: Optional[str] = Field(
        default=None,
        description="Verbose logs from DeepEval/GEval judge when enabled",
    )


class ScoredMetric(BaseModel):
    """What a metric handler hands back when a 2-tuple cannot carry it.

    The handler contract is ``evaluate(...) -> tuple[Optional[float], str]``,
    which fits a metric whose native scale is already [0, 1]. A metric on
    another scale loses the native value, its range and its own pass rule
    through that tuple, and the rollup needs all three. A handler that has
    them returns this instead, and it reaches finalization in band rather
    than through a side channel.
    """

    score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Reported score, normalized to [0, 1]"
    )
    reason: str = Field(default="", description="Explanation of the score")
    raw_score: Optional[float] = Field(
        default=None, description="Score on the metric's native scale"
    )
    score_min: Optional[float] = Field(
        default=None, description="Minimum of the native scale"
    )
    score_max: Optional[float] = Field(
        default=None, description="Maximum of the native scale"
    )
    pass_condition: Optional[str] = Field(
        default=None,
        description="Pass rule the metric declares, stated on the native scale",
    )

    @classmethod
    def from_handler(
        cls, outcome: Union["ScoredMetric", tuple[Optional[float], str]]
    ) -> "ScoredMetric":
        """Normalize a handler's return value.

        Most handlers still return the 2-tuple; those results simply carry
        no native fields.
        """
        if isinstance(outcome, ScoredMetric):
            return outcome
        score, reason = outcome
        return cls(score=score, reason=reason)


class MetricResult(BaseModel):
    """Model for framework metric result."""

    result: str = Field(..., description="Evaluation result status")
    score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Score between 0 and 1"
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Threshold for pass/fail",
    )
    raw_score: Optional[float] = Field(
        default=None,
        description=(
            "Score on the metric's native scale, when that scale is not [0, 1]. "
            "'score' always stays normalised to [0, 1]; this field keeps the "
            "untransformed value so it is not lost."
        ),
    )
    score_min: Optional[float] = Field(
        default=None, description="Minimum of the metric's native score scale"
    )
    score_max: Optional[float] = Field(
        default=None, description="Maximum of the metric's native score scale"
    )
    pass_condition: Optional[str] = Field(
        default=None,
        description=(
            "Pass rule the metric itself declares, stated on its native scale. "
            "Distinct from 'threshold', which is this framework's rule on 'score'."
        ),
    )
    reason: str = Field(default="", description="Explanation of the result")
    judge_llm_input_tokens: int = Field(
        default=0, ge=0, description="Judge LLM input tokens used"
    )
    judge_llm_output_tokens: int = Field(
        default=0, ge=0, description="Judge LLM output tokens used"
    )
    embedding_tokens: int = Field(default=0, ge=0, description="Embedding tokens used")
    judge_scores: Optional[list[JudgeScore]] = Field(
        default=None,
        description="Per-judge scores when using judge panel (for transparency)",
    )

    @field_validator("result")
    @classmethod
    def validate_result(cls, v: str) -> str:
        """Validate result is valid status."""
        if v not in SUPPORTED_RESULT_STATUSES:
            raise ValueError(f"Result must be one of {SUPPORTED_RESULT_STATUSES}")
        return v


class EvaluationResult(MetricResult, StreamingMetricsMixin):
    """Single evaluation result."""

    model_config = ConfigDict(extra="forbid")

    conversation_group_id: str = Field(
        ..., min_length=1, description="Conversation group identifier"
    )
    agent: Optional[str] = Field(
        default=None,
        description=(
            "Agent under evaluation, for grouping results by the system scored "
            "rather than by the framework that scored it. None when no agent is "
            "configured, as in an offline run over pre-populated responses."
        ),
    )
    tag: set[str] = Field(
        default={"eval"},
        min_length=1,
        description="Tag(s) for grouping and filtering results",
    )
    turn_id: Optional[str] = Field(
        default=None, description="Turn ID if turn-level evaluation"
    )
    metric_identifier: str = Field(
        ...,
        min_length=1,
        description="Metric identifier (e.g., 'ragas:response_relevancy')",
    )
    metric_metadata: Optional[str] = Field(
        default=None,
        description="Metric metadata for evaluation (JSON, excludes identifier and threshold)",
    )
    query: str = Field(default="", description="Query text")
    response: str = Field(default="", description="Response text")
    execution_time: float = Field(
        default=0.0, ge=0, description="Execution time for entire turn in seconds"
    )
    evaluation_latency: float = Field(
        default=0.0, ge=0, description="Evaluation latency in seconds"
    )
    agent_latency: float = Field(
        default=0.0,
        ge=0,
        description="API latency in seconds (per turn or average for conversation)",
    )
    api_input_tokens: int = Field(default=0, ge=0, description="API input tokens used")
    api_output_tokens: int = Field(
        default=0, ge=0, description="API output tokens used"
    )
    tool_calls: Optional[str] = Field(
        default=None, description="Actual tool calls formatted as string"
    )
    contexts: Optional[str] = Field(
        default=None, description="Contexts formatted as string"
    )
    expected_response: Optional[str | list[str]] = Field(
        default=None,
        description="Expected response or list of responses for comparison",
    )
    expected_intent: Optional[str] = Field(
        default=None, description="Expected intent for intent evaluation"
    )
    expected_keywords: Optional[str] = Field(
        default=None,
        description="Expected keywords formatted as string",
    )
    expected_tool_calls: Optional[str] = Field(
        default=None, description="Expected tool calls formatted as string"
    )
    signals: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Curate signals carried from the turn (e.g. exit_reason, user_feedback), "
            "so the curator can reconcile them with this result without the input file."
        ),
    )

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, v: str | list) -> set[str]:
        """Normalize tag to set[str] for backward compatibility with single string."""
        return _normalize_tag(v)


class EvaluationScope(BaseModel):
    """Scope and parameters for metric evaluation."""

    turn_idx: Optional[int] = Field(
        default=None, ge=0, description="Turn index for turn-level evaluation"
    )
    turn_data: Optional[TurnData] = Field(
        default=None, description="Turn data for turn-level evaluation"
    )
    is_conversation: bool = Field(
        default=False, description="Whether this is conversation-level evaluation"
    )


class EvaluationRequest(BaseModel):
    """Evaluation request data model with validation."""

    conv_data: EvaluationData = Field(..., description="Conversation data")
    metric_identifier: str = Field(
        ..., min_length=1, description="Metric identifier (e.g., 'ragas:faithfulness')"
    )
    is_conversation: bool = Field(
        default=False, description="Whether this is conversation-level evaluation"
    )
    turn_idx: Optional[int] = Field(
        default=None, ge=0, description="Turn index for turn-level evaluation"
    )
    turn_data: Optional[TurnData] = Field(
        default=None, description="Turn data for turn-level evaluation"
    )

    # Computed field for convenience
    turn_id: Optional[str] = Field(
        default=None, description="Turn ID extracted from turn_data"
    )

    def model_post_init(self, context: Any, /) -> None:
        """Post-initialization to set computed fields."""
        if self.turn_data:
            self.turn_id = self.turn_data.turn_id  # pylint: disable=no-member

    @classmethod
    def for_turn(
        cls,
        conv_data: EvaluationData,
        metric_identifier: str,
        turn_idx: int,
        turn_data: TurnData,
    ) -> "EvaluationRequest":
        """Create request for turn-level evaluation."""
        return cls(
            conv_data=conv_data,
            metric_identifier=metric_identifier,
            is_conversation=False,
            turn_idx=turn_idx,
            turn_data=turn_data,
        )

    @classmethod
    def for_conversation(
        cls, conv_data: EvaluationData, metric_identifier: str
    ) -> "EvaluationRequest":
        """Create request for conversation-level evaluation."""
        return cls(
            conv_data=conv_data,
            metric_identifier=metric_identifier,
            is_conversation=True,
        )
