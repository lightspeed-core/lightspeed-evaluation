"""Data validation of input data before evaluation."""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import yaml
from pydantic import ValidationError

from lightspeed_evaluation.core.constants import DEPRECATED_METRIC_NAMES
from lightspeed_evaluation.core.models import EvaluationData, TurnData
from lightspeed_evaluation.core.models.data import DatasetMetadata
from lightspeed_evaluation.core.system.exceptions import DataValidationError

if TYPE_CHECKING:
    from lightspeed_evaluation.core.models import SystemConfig

# Metric requirements mapping
METRIC_REQUIREMENTS = {
    "ragas:faithfulness": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "ragas:response_relevancy": {
        "required_fields": ["response"],
        "description": "requires 'response' field",
    },
    "ragas:factual_correctness": {
        "required_fields": ["response", "expected_response"],
        "description": "requires 'response' and 'expected_response' fields",
    },
    "ragas:quoted_spans_alignment": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "deepeval:answer_relevancy": {
        "required_fields": ["response"],
        "description": "requires 'response' field",
    },
    "deepeval:faithfulness": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "deepeval:faithfulness_penalize_ambiguous": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "deepeval:prompt_alignment": {
        "required_fields": ["response"],
        "description": "requires 'response' field",
    },
    "ragas:context_recall": {
        "required_fields": ["response", "contexts", "expected_response"],
        "description": "requires 'response', 'contexts', and 'expected_response' fields",
    },
    "ragas:context_relevance": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "ragas:context_precision": {
        "required_fields": ["response", "contexts", "expected_response"],
        "description": "requires 'response', 'contexts', and 'expected_response' fields",
    },
    "ragas:context_utilization": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    # Deprecated aliases (backward compatibility)
    "ragas:context_precision_with_reference": {
        "required_fields": ["response", "contexts", "expected_response"],
        "description": "requires 'response', 'contexts', and 'expected_response' fields",
    },
    "ragas:context_precision_without_reference": {
        "required_fields": ["response", "contexts"],
        "description": "requires 'response' and 'contexts' fields",
    },
    "custom:keywords_eval": {
        "required_fields": ["response", "expected_keywords"],
        "description": "requires 'response' and 'expected_keywords' fields",
    },
    "custom:answer_correctness": {
        "required_fields": ["response", "expected_response"],
        "description": "requires 'response' and 'expected_response' fields",
    },
    "custom:intent_eval": {
        "required_fields": ["response", "expected_intent"],
        "description": "requires 'response' and 'expected_intent' fields",
    },
    "custom:tool_eval": {
        "required_fields": ["tool_calls", "expected_tool_calls"],
        "description": (
            "requires 'tool_calls' and 'expected_tool_calls' fields "
            "with 'tool_name', 'arguments', and optional 'result'"
        ),
    },
    "custom:loop_eval": {
        "required_fields": ["tool_calls"],
        "allow_empty_fields": ["tool_calls"],
        "description": ("requires 'tool_calls' field (empty list is valid: no loops)"),
    },
    "custom:openshift_agentic_run_status": {
        "required_fields": ["expected_openshift_agentic_run_status"],
        "description": "requires 'expected_openshift_agentic_run_status' field",
    },
    "custom:openshift_agentic_run_evaluation_correctness": {
        "required_fields": ["response", "expected_outcome"],
        "description": (
            "requires 'response' and 'expected_outcome' fields "
            "(Markdown workflow summary from OpenshiftAgenticRunAmender)"
        ),
    },
    "nlp:mrr": {
        "required_fields": ["contexts", "expected_contexts"],
        "description": "requires 'contexts' and 'expected_contexts' fields",
    },
    "script:action_eval": {
        "required_fields": ["verify_script"],
        "description": "requires 'verify_script' field",
    },
}

# NLP metrics share identical requirements - add them programmatically
_NLP_METRIC_REQUIREMENTS = {
    "required_fields": ["response", "expected_response"],
    "description": "requires 'response' and 'expected_response' fields",
}
for _nlp_metric in ["nlp:bleu", "nlp:rouge", "nlp:semantic_similarity_distance"]:
    METRIC_REQUIREMENTS[_nlp_metric] = _NLP_METRIC_REQUIREMENTS

# Fields that may be populated by the API when API is enabled
API_POPULATED_FIELDS = ("response", "contexts", "tool_calls")


def format_pydantic_error(error: ValidationError) -> str:
    """Format Pydantic validation error for better readability."""
    errors = []
    for err in error.errors():
        field = " -> ".join(str(loc) for loc in err["loc"])
        message = err["msg"]
        errors.append(f"{field}: {message}")
    return "; ".join(errors)


def _is_field_empty(value: Optional[str | list | dict]) -> bool:
    """Return True if value is considered empty for required-field validation."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def check_metric_required_data(
    turn_data: TurnData, metric_identifier: str
) -> tuple[bool, str]:
    """Check that all required data for a metric is present and non-empty.

    Used at evaluation time (after API amendment) to ensure actual data is
    available. When a required field is missing or empty, the metric should
    be skipped and an ERROR result returned instead of running the metric.

    Args:
        turn_data: Turn data (with actual values after API if enabled).
        metric_identifier: Metric id (e.g. 'ragas:faithfulness').

    Returns:
        (True, "") if all required fields are present and non-empty.
        (False, error_message) if any required field is missing or empty.
    """
    if metric_identifier not in METRIC_REQUIREMENTS:
        return True, ""

    requirements = METRIC_REQUIREMENTS[metric_identifier]
    required_fields = requirements["required_fields"]
    description = requirements["description"]
    allow_empty_fields = set(requirements.get("allow_empty_fields", []))

    for field_name in required_fields:
        field_value = getattr(turn_data, field_name, None)
        if field_name in allow_empty_fields:
            if field_value is None:
                return (
                    False,
                    f"Metric '{metric_identifier}' {description}: "
                    f"required field '{field_name}' is missing",
                )
            continue
        if _is_field_empty(field_value):
            return (
                False,
                f"Metric '{metric_identifier}' {description}: "
                f"required field '{field_name}' is missing or empty",
            )
    return True, ""


class DataValidator:  # pylint: disable=too-few-public-methods
    """Data validator for evaluation data.

    Single entry point: load_evaluation_data() which handles loading,
    validation, and optional script validation.
    """

    def __init__(
        self,
        api_enabled: bool = False,
        fail_on_invalid_data: bool = True,
        system_config: Optional["SystemConfig"] = None,
    ) -> None:
        """Initialize validator.

        Args:
            api_enabled: Whether the API is enabled (allows missing response fields).
            fail_on_invalid_data: Whether to fail on invalid conversations.
            system_config: SystemConfig providing metric name sets. When provided,
                metric availability is validated against the config's metadata
                rather than module-level globals.
        """
        self.validation_errors: list[str] = []
        self.evaluation_data: Optional[list[EvaluationData]] = None
        self.dataset_metadata: Optional[DatasetMetadata] = None
        self.api_enabled = api_enabled
        self.original_data_path: Optional[str] = None
        self.fail_on_invalid_data = fail_on_invalid_data
        self._system_config = system_config

    @property
    def _turn_level_metrics(self) -> set[str]:
        """Turn-level metric names derived from system config."""
        if self._system_config:
            return self._system_config.turn_level_metric_names
        return set()

    @property
    def _conversation_level_metrics(self) -> set[str]:
        """Conversation-level metric names derived from system config."""
        if self._system_config:
            return self._system_config.conversation_level_metric_names
        return set()

    def _load_and_parse_yaml(self, data_path: str) -> list[EvaluationData]:
        """Load a YAML file and convert each entry to an EvaluationData model.

        Supports two root formats for backward compatibility:

        1. **List format** (original): YAML root is a list of conversations.
        2. **Dict format** (new): YAML root is a dict with optional ``metadata``
           and required ``conversations`` keys.

        When the dict format is used, dataset-level metadata is parsed and
        stored on ``self.dataset_metadata``.

        Args:
            data_path: Path to the evaluation data YAML file.

        Returns:
            List of parsed EvaluationData objects.

        Raises:
            DataValidationError: If the file is missing, malformed, or
                contains entries that fail Pydantic validation.
        """
        try:
            with open(data_path, "r", encoding="utf-8") as f:
                raw_data = yaml.safe_load(f)
        except FileNotFoundError as exc:
            raise DataValidationError(
                f"Evaluation data file not found: {data_path}"
            ) from exc
        except yaml.YAMLError as e:
            raise DataValidationError(f"Invalid YAML syntax in {data_path}: {e}") from e

        if raw_data is None:
            raise DataValidationError("Empty or invalid YAML file")

        self.dataset_metadata = None
        raw_conversations = self._extract_conversations_and_metadata(raw_data)

        evaluation_data = []
        for i, data_dict in enumerate(raw_conversations):
            try:
                eval_data = EvaluationData(**data_dict)
                evaluation_data.append(eval_data)
            except ValidationError as e:
                conversation_id = data_dict.get(
                    "conversation_group_id", f"item_{i + 1}"
                )
                error_details = format_pydantic_error(e)
                raise DataValidationError(
                    f"Validation error in conversation '{conversation_id}': {error_details}"
                ) from e
            except Exception as e:
                raise DataValidationError(
                    f"Failed to parse evaluation data item {i + 1}: {e}"
                ) from e
        return evaluation_data

    def _extract_conversations_and_metadata(self, raw_data: object) -> list[dict]:
        """Extract conversation list and optional dataset metadata from raw YAML.

        Args:
            raw_data: Parsed YAML data (list or dict).

        Returns:
            List of raw conversation dicts.

        Raises:
            DataValidationError: If the structure is invalid.
        """
        if isinstance(raw_data, list):
            return raw_data

        if isinstance(raw_data, dict):
            if "conversations" not in raw_data:
                raise DataValidationError(
                    "YAML root is a dict but missing required 'conversations' key. "
                    "Expected either a list of conversations or a dict with "
                    "'conversations' (and optional 'metadata') keys."
                )

            metadata_raw = raw_data.get("metadata")
            if metadata_raw is not None:
                if not isinstance(metadata_raw, dict):
                    raise DataValidationError(
                        f"'metadata' must be a mapping, "
                        f"got {type(metadata_raw).__name__}"
                    )
                try:
                    self.dataset_metadata = DatasetMetadata(**metadata_raw)
                except ValidationError as e:
                    error_details = format_pydantic_error(e)
                    raise DataValidationError(
                        f"Invalid dataset metadata: {error_details}"
                    ) from e

            raw_conversations = raw_data["conversations"]
            if not isinstance(raw_conversations, list):
                raise DataValidationError(
                    "'conversations' must be a list, "
                    f"got {type(raw_conversations).__name__}"
                )
            return raw_conversations

        raise DataValidationError(
            f"YAML root must be a list or a dict with 'conversations' key, "
            f"got {type(raw_data).__name__}"
        )

    def _apply_metrics_filter(
        self, evaluation_data: list[EvaluationData], metrics: list[str]
    ) -> None:
        """Filter turn_metrics and conversation_metrics to only requested metrics.

        When a turn or conversation has explicit metrics, keeps only those in
        the requested set.  When metrics are None (inherited from defaults),
        materialises the defaults first, then filters.

        Args:
            evaluation_data: List of evaluation data to mutate in place.
            metrics: Non-empty list of metric identifiers to keep.
        """
        metrics_set = set(metrics)
        for eval_data in evaluation_data:
            for turn in eval_data.turns:
                if turn.turn_metrics is not None:
                    turn.turn_metrics = [
                        m for m in turn.turn_metrics if m in metrics_set
                    ]
                elif self._system_config is not None:
                    turn_defaults = self._system_config.default_turn_metrics_metadata
                    turn.turn_metrics = [
                        m
                        for m, meta in turn_defaults.items()
                        if meta.get("default", False) and m in metrics_set
                    ]

            if eval_data.conversation_metrics is not None:
                eval_data.conversation_metrics = [
                    m for m in eval_data.conversation_metrics if m in metrics_set
                ]
            elif self._system_config is not None:
                conv_defaults = (
                    self._system_config.default_conversation_metrics_metadata
                )
                eval_data.conversation_metrics = [
                    m
                    for m, meta in conv_defaults.items()
                    if meta.get("default", False) and m in metrics_set
                ]

    def load_evaluation_data(
        self,
        data_path: str,
        tags: Optional[list[str]] = None,
        conv_ids: Optional[list[str]] = None,
        metrics: Optional[list[str]] = None,
    ) -> list[EvaluationData]:
        """Load, filter, and validate evaluation data from YAML file.

        Filtering logic:
        - no tags, no conv_ids -> return all conversations
        - tags set, no conv_ids -> return conversations with matching tags
        - no tags, conv_ids set -> return conversations with matching IDs
        - both set -> return conversations matching either tag OR conv_id

        Args:
            data_path: Path to the evaluation data YAML file
            tags: Optional list of tags to filter by
            conv_ids: Optional list of conversation group IDs to filter by
            metrics: Optional list of metrics to run (filters each turn's turn_metrics)

        Returns:
            Filtered and validated list of Evaluation Data
        """
        self.original_data_path = data_path

        evaluation_data = self._load_and_parse_yaml(data_path)
        evaluation_data = self._filter_by_scope(evaluation_data, tags, conv_ids)
        evaluation_data = [e for e in evaluation_data if not e.skip]

        if metrics:
            self._apply_metrics_filter(evaluation_data, metrics)

        if not self._validate_evaluation_data(evaluation_data):
            raise DataValidationError("Evaluation data validation failed")

        if self.api_enabled:
            self._validate_scripts(evaluation_data)

        self.evaluation_data = evaluation_data
        return evaluation_data

    def _filter_by_scope(
        self,
        evaluation_data: list[EvaluationData],
        tags: Optional[list[str]] = None,
        conv_ids: Optional[list[str]] = None,
    ) -> list[EvaluationData]:
        """Filter evaluation data based on tags and/or conversation group IDs.

        Args:
            evaluation_data: List of conversation group data to filter
            tags: Optional list of tags to filter by
            conv_ids: Optional list of conversation group IDs to filter by

        Returns:
            Filtered list of Evaluation Data matching the criteria
        """
        total_count = len(evaluation_data)

        if not tags and not conv_ids:
            print(f"📋 Evaluation data loaded: {total_count} conversations")
            return evaluation_data

        tag_set = set(tags) if tags else set()
        conv_id_set = set(conv_ids) if conv_ids else set()

        filtered = [
            conv_data
            for conv_data in evaluation_data
            if any(t in tag_set for t in conv_data.tag)
            or conv_data.conversation_group_id in conv_id_set
        ]

        print(
            f"📋 Evaluation data: {len(filtered)} of {total_count} "
            "conversations (filtered)"
        )
        return filtered

    def _validate_evaluation_data(self, evaluation_data: list[EvaluationData]) -> bool:
        """Validate metrics availability and requirements for all evaluation data."""
        self.validation_errors = []

        for data in evaluation_data:
            self._validate_metrics_availability(data)
            self._validate_metric_requirements(data)

        if self.validation_errors:
            print("❌ Validation Errors:")
            for error in self.validation_errors:
                print(f"  • {error}")

            if self.fail_on_invalid_data:
                return False

            print("❌ Validation Errors!, ignoring as instructed")
            return True

        validation_msg = "✅ All data validation passed"
        if self.api_enabled:
            validation_msg += " (API mode - data will be enhanced via API)"
        print(validation_msg)
        return True

    def _validate_metrics_availability(self, data: EvaluationData) -> None:
        """Validate that specified metrics are available/supported."""
        # Skip validation when no system_config was provided (metric sets empty)
        if not self._turn_level_metrics and not self._conversation_level_metrics:
            return

        conversation_id = data.conversation_group_id

        # Validate per-turn metrics
        for turn_data in data.turns:
            if turn_data.turn_metrics:
                for metric in turn_data.turn_metrics:
                    canonical = DEPRECATED_METRIC_NAMES.get(metric, metric)
                    if (
                        metric not in self._turn_level_metrics
                        and canonical not in self._turn_level_metrics
                    ):
                        turn_data.add_invalid_metric(metric)
                        self.validation_errors.append(
                            f"Conversation {conversation_id}, Turn {turn_data.turn_id}: "
                            f"Unknown turn metric '{metric}'"
                        )

        # Validate conversation metrics
        if data.conversation_metrics:
            for metric in data.conversation_metrics:
                canonical = DEPRECATED_METRIC_NAMES.get(metric, metric)
                if (
                    metric not in self._conversation_level_metrics
                    and canonical not in self._conversation_level_metrics
                ):
                    data.add_invalid_metric(metric)
                    self.validation_errors.append(
                        f"Conversation {conversation_id}: Unknown conversation metric '{metric}'"
                    )

    def _validate_metric_requirements(self, data: EvaluationData) -> None:
        """Validate that required fields exist for specified metrics."""
        conversation_group_id = data.conversation_group_id

        field_errors = self._check_metric_requirements(data, self.api_enabled)

        # No errors
        if not field_errors:
            return

        # Add conversation group ID prefix to errors
        for error in field_errors:
            self.validation_errors.append(
                f"Conversation {conversation_group_id}: {error}"
            )

    def _check_metric_requirements(
        self, data: EvaluationData, api_enabled: bool = True
    ) -> list[str]:
        """Check required fields for turn- and conversation-level metrics."""
        errors: list[str] = []
        conversation_metrics = data.conversation_metrics or []

        for turn_data in data.turns:
            turn_metrics: list[str] = turn_data.turn_metrics or []
            metrics: list[str] = list(
                dict.fromkeys(turn_metrics + conversation_metrics)
            )
            for metric in metrics:
                error = self._metric_field_error(turn_data, metric, api_enabled)
                if error is None:
                    continue
                if metric in turn_metrics:
                    turn_data.add_invalid_metric(metric)
                if metric in conversation_metrics:
                    data.add_invalid_metric(metric)
                errors.append(error)

        return errors

    def _metric_field_error(
        self,
        turn_data: TurnData,
        metric: str,
        api_enabled: bool,
    ) -> Optional[str]:
        """Return a requirement error for ``metric`` on ``turn_data``, if any."""
        if metric not in METRIC_REQUIREMENTS:
            return None
        if metric.startswith("script:") and not self.api_enabled:
            return None

        requirements = METRIC_REQUIREMENTS[metric]
        allow_empty = set(requirements.get("allow_empty_fields", []))

        for field_name in requirements["required_fields"]:
            field_value = getattr(turn_data, field_name, None)
            if (
                field_name in API_POPULATED_FIELDS
                and api_enabled
                and field_value is None
            ):
                continue
            if field_name in allow_empty and field_value is not None:
                continue
            if _is_field_empty(field_value):
                api_context = (
                    " when API is disabled"
                    if field_name in API_POPULATED_FIELDS and not api_enabled
                    else ""
                )
                return (
                    f"TurnData {turn_data.turn_id}: Metric '{metric}' "
                    f"{requirements['description']}{api_context}"
                )
        return None

    def _validate_scripts(self, evaluation_data: list[EvaluationData]) -> None:
        """Validate all script paths when API is enabled."""
        for data in evaluation_data:
            # Validate conversation-level scripts
            data.setup_script = self._validate_single_script(
                data.setup_script, "Setup", data.conversation_group_id
            )
            data.cleanup_script = self._validate_single_script(
                data.cleanup_script, "Cleanup", data.conversation_group_id
            )

            # Validate turn-level scripts
            for turn in data.turns:
                turn.verify_script = self._validate_single_script(
                    turn.verify_script,
                    "Verify",
                    f"{data.conversation_group_id}, Turn {turn.turn_id}",
                )

    def _validate_single_script(
        self,
        script_file: Optional[str | Path],
        script_type: str,
        context: str,
    ) -> Optional[Path]:
        """Validate a single script file and return the validated Path object."""
        if script_file is None:
            return None

        if isinstance(script_file, str):
            script_file = Path(script_file)

        # Expand user home directory shortcuts
        script_file = script_file.expanduser()

        # Resolve relative paths against the YAML file directory, not CWD
        if not script_file.is_absolute() and self.original_data_path:
            yaml_dir = Path(self.original_data_path).parent
            script_file = (yaml_dir / script_file).resolve()
        else:
            script_file = script_file.resolve()

        # Validate existence and file type
        if not script_file.exists():
            raise DataValidationError(
                f"Conversation {context}: {script_type} script not found: {script_file}"
            )

        if not script_file.is_file():
            raise DataValidationError(
                f"Conversation {context}: {script_type} script path is not a file: {script_file}"
            )

        # Check if script is executable or can be made executable
        if not os.access(script_file, os.X_OK):
            try:
                script_file.chmod(0o755)
            except (OSError, PermissionError) as exc:
                raise DataValidationError(
                    f"Conversation {context}: {script_type} script is not executable: {script_file}"
                ) from exc

        return script_file
