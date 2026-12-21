"""Evaluation Pipeline - Main evaluation orchestrator."""

import asyncio
import concurrent.futures
import logging
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any, Optional, cast, get_args, get_origin

import litellm
import tqdm
from pydantic import BaseModel

from lightspeed_evaluation.core.llm.litellm_patch import litellm_state_lock
from lightspeed_evaluation.core.metrics.manager import MetricManager
from lightspeed_evaluation.core.models import (
    EvaluationData,
    EvaluationResult,
    SystemConfig,
)
from lightspeed_evaluation.core.models.agents import (
    HttpApiAgentConfig,
    OpenshiftAgenticRunAgentConfig,
)
from lightspeed_evaluation.core.output.data_persistence import save_evaluation_data
from lightspeed_evaluation.core.script import ScriptExecutionManager
from lightspeed_evaluation.core.storage import (
    BaseStorageBackend,
    RunInfo,
    create_pipeline_storage_backend,
    get_file_config,
)
from lightspeed_evaluation.core.system import ConfigLoader
from lightspeed_evaluation.core.system.exceptions import (
    ConfigurationError,
    StorageError,
)
from lightspeed_evaluation.pipeline.evaluation.driver import AgentDriver
from lightspeed_evaluation.pipeline.evaluation.errors import EvaluationErrorHandler
from lightspeed_evaluation.pipeline.evaluation.evaluator import MetricsEvaluator
from lightspeed_evaluation.pipeline.evaluation.processor import (
    ConversationProcessor,
    ProcessorComponents,
)
from lightspeed_evaluation.pipeline.evaluation.registry import AgentDriverRegistry

if TYPE_CHECKING:
    from lightspeed_evaluation.core.models.data import DatasetMetadata

logger = logging.getLogger(__name__)


def _is_flat_agent_field(name: str, value: Any) -> bool:
    """Recognize field shapes without validating partial nested configuration."""
    for model in (HttpApiAgentConfig, OpenshiftAgenticRunAgentConfig):
        field = model.model_fields.get(name)
        if field is None:
            continue
        field_types = (field.annotation, *get_args(field.annotation))
        if value is None:
            if type(None) in field_types:
                return True
        elif isinstance(value, dict):
            if any(
                get_origin(field_type) is dict
                or (isinstance(field_type, type) and issubclass(field_type, BaseModel))
                for field_type in field_types
            ):
                return True
        else:
            return True
    return False


def _resolve_eval_data_agent_config(
    agent_config: Optional[dict[str, Any]],
    agent_name: Optional[str],
) -> Optional[dict[str, Any]]:
    """Extract agent-specific config from flat or keyed format.

    Flat format (applies to all agents): {"timeout": 1200}
    Keyed format (per-agent): {"model_a": {"timeout": 300}}

    When every value is a dict or null, an unambiguous selected-agent entry
    takes precedence over flat fields in sibling entries. A null agent entry
    means "no override". Otherwise, known fields with compatible shapes select
    flat format. Ambiguous flat/keyed overrides for the selected agent are rejected.
    """
    if not agent_config:
        return None
    is_keyed = all(v is None or isinstance(v, dict) for v in agent_config.values())
    if is_keyed and agent_name is not None and agent_name in agent_config:
        if _is_flat_agent_field(agent_name, agent_config[agent_name]):
            raise ConfigurationError(
                f"Ambiguous agent_config for agent '{agent_name}': this value can be "
                "a flat configuration field or a keyed agent override. "
                "Rename the agent to a name distinct from configuration fields."
            )
        return cast(Optional[dict[str, Any]], agent_config[agent_name])
    if any(_is_flat_agent_field(key, value) for key, value in agent_config.items()):
        return agent_config
    if is_keyed:
        return None
    return agent_config


class EvaluationPipeline:  # pylint: disable=too-many-instance-attributes
    """Evaluation pipeline - orchestrates the evaluation process through different stages.

    Responsibilities:
    - Initialize and coordinate components
    - Orchestrate evaluation flow
    - Collect results
    - Save amended data
    """

    def __init__(self, config_loader: ConfigLoader, output_dir: Optional[str] = None):
        """Initialize evaluation pipeline with config and create components."""
        self.config_loader = config_loader
        if not config_loader.system_config:
            raise ValueError("SystemConfig must be loaded before initializing pipeline")

        self.system_config: SystemConfig = config_loader.system_config
        self.original_data_path: Optional[str] = None
        file_config = get_file_config(config_loader.system_config.storage)
        self.output_dir = output_dir or file_config.output_dir

        self.storage_backend: BaseStorageBackend = create_pipeline_storage_backend(
            config_loader.system_config.storage,
            system_config=config_loader.system_config,
            output_dir_override=output_dir,
        )

        # Initialize components
        self._initialize_components()
        logger.info("Evaluation Pipeline initialized")

    def _initialize_components(self) -> None:
        """Initialize all required components."""
        config = self.config_loader.system_config
        if config is None:
            raise ValueError(
                "SystemConfig must be loaded before initializing components"
            )

        # Metric manager
        metric_manager = MetricManager(config)

        # Create agent driver registry and default driver
        self._registry = AgentDriverRegistry()
        self._default_driver = self._create_default_driver()

        error_handler = EvaluationErrorHandler()

        # Create script execution manager
        script_manager = ScriptExecutionManager()

        # Create metrics evaluator with script manager
        metrics_evaluator = MetricsEvaluator(
            self.config_loader, metric_manager, script_manager
        )

        # Create processor components
        processor_components = ProcessorComponents(
            metrics_evaluator=metrics_evaluator,
            error_handler=error_handler,
            metric_manager=metric_manager,
            script_manager=script_manager,
        )

        # Conversation processor
        self.conversation_processor = ConversationProcessor(
            self.config_loader,
            processor_components,
        )

    def _create_default_driver(self) -> AgentDriver:
        """Create the default agent driver from system config."""
        _name, agent_config = self._resolve_default_agent_config()
        enabled = (
            self.system_config.agents is not None and self.system_config.agents.enabled
        )
        return self._registry.create_driver(agent_config, enabled=enabled)

    def _resolve_default_agent_config(self) -> tuple[str, dict[str, Any]]:
        """Resolve the default agent configuration.

        Returns:
            Tuple of (agent_name, config_dict).
        """
        config = self.system_config
        if config.agents is not None and config.agents.default.agent is not None:
            return config.agents.resolve_agent_config()
        return ("http_api", {"type": "http_api"})

    def _validate_trace_source_reference(self, conv_data: EvaluationData) -> None:
        """Validate the conversation's effective trace_source reference.

        Raises:
            ConfigurationError: If the merged reference is not a string, or
                names a source missing from the registry.
        """
        if not conv_data.agent and not conv_data.agent_config:
            return
        if self.system_config.agents is None:
            return
        if not self.system_config.agents.enabled:
            return

        agent_name, agent_config = self.system_config.agents.resolve_agent_config(
            agent_name=conv_data.agent[0] if conv_data.agent else None
        )
        agent_config_override = _resolve_eval_data_agent_config(
            conv_data.agent_config, agent_name
        )
        agent_config.update(agent_config_override or {})
        trace_source_ref = agent_config.get("trace_source")
        if trace_source_ref is None or trace_source_ref in ("", "none"):
            return
        if not isinstance(trace_source_ref, str):
            raise ConfigurationError(
                f"Conversation '{conv_data.conversation_group_id}' trace_source "
                f"must be a string, got {type(trace_source_ref).__name__}"
            )
        if trace_source_ref not in (self.system_config.trace_sources or {}):
            raise ConfigurationError(
                f"Conversation '{conv_data.conversation_group_id}' references "
                f"unknown trace_source '{trace_source_ref}'. Defined "
                f"trace_sources: {list(self.system_config.trace_sources or {}) or 'none'}"
            )

    def _resolve_driver_for_conversation(
        self, conv_data: EvaluationData
    ) -> tuple[AgentDriver, bool]:
        """Resolve the agent driver for a conversation.

        Returns:
            Tuple of (driver, is_per_conversation). The boolean indicates whether
            the driver was created specifically for this conversation and should
            be closed after use.

        Trace-source references are validated up front (see
        _process_eval_data), so the merged reference is known to be either
        a registered source name or a disable sentinel by the time a driver
        is created.
        """
        if not conv_data.agent and not conv_data.agent_config:
            return self._default_driver, False

        if self.system_config.agents is None:
            raise ConfigurationError(
                f"Conversation '{conv_data.conversation_group_id}' specifies "
                f"agent overrides but no agents configuration is defined"
            )

        if not self.system_config.agents.enabled:
            return self._default_driver, False

        agent_name, agent_config = self.system_config.agents.resolve_agent_config(
            agent_name=conv_data.agent[0] if conv_data.agent else None
        )
        agent_config_override = _resolve_eval_data_agent_config(
            conv_data.agent_config, agent_name
        )
        agent_config.update(agent_config_override or {})
        trace_source_ref = agent_config.get("trace_source")
        if (
            trace_source_ref
            and trace_source_ref != "none"
            and trace_source_ref not in (self.system_config.trace_sources or {})
        ):
            # Defensive: run_evaluation pre-validates; guard direct callers.
            raise ConfigurationError(
                f"Conversation '{conv_data.conversation_group_id}' references "
                f"unknown trace_source '{trace_source_ref}'. Defined "
                f"trace_sources: {list(self.system_config.trace_sources or {}) or 'none'}"
            )
        return (
            self._registry.create_driver(
                agent_config, enabled=self.system_config.agents.enabled
            ),
            True,
        )

    def run_evaluation(
        self,
        evaluation_data: list[EvaluationData],
        original_data_path: Optional[str] = None,
        dataset_metadata: Optional["DatasetMetadata"] = None,
    ) -> list[EvaluationResult]:
        """Run evaluation on provided data.

        Args:
            evaluation_data: List of conversation data to evaluate
            original_data_path: Path to original data file for saving updates
            dataset_metadata: Optional dataset-level metadata to preserve in
                amended output.

        Returns:
            List of evaluation results.
        """
        self.original_data_path = original_data_path
        logger.info("Starting evaluation")

        run_name = original_data_path or "evaluation"
        self.storage_backend.initialize(RunInfo(name=run_name))

        eval_succeeded = False
        try:
            # Process each conversation
            logger.info("Processing conversations")
            results = self._process_eval_data(evaluation_data)
            eval_succeeded = True
        finally:
            self.storage_backend.set_evaluation_context(evaluation_data)
            # Pass success so backends (e.g. MLflow) can mark complete vs failed
            # while still writing final aggregation / reports from incremental data.
            self.storage_backend.finalize(success=eval_succeeded)
            self.storage_backend.close()

        if self.system_config.agents is not None and self.system_config.agents.enabled:
            logger.info("Saving amended evaluation data")
            self._save_amended_data(evaluation_data, dataset_metadata)

        logger.info("Evaluation complete: %d results generated", len(results))
        return results

    def _process_eval_data(
        self, evaluation_data: list[EvaluationData]
    ) -> list[EvaluationResult]:
        """Process the conversations from the evaluation_data."""
        # Validate all effective trace_source references before submitting
        # work, so a bad reference fails before any conversation starts
        # instead of aborting mid-run with orphaned results.
        for conv_data in evaluation_data:
            self._validate_trace_source_reference(conv_data)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.system_config.core.max_threads
        ) as executor:
            futures = {
                executor.submit(self._process_conversation, c): c
                for c in evaluation_data
            }
            results: list[EvaluationResult] = []
            for future in tqdm.tqdm(
                concurrent.futures.as_completed(futures), total=len(evaluation_data)
            ):
                conversation_results = future.result()
                # Batch save results per conversation (more efficient than individual saves)
                if conversation_results:
                    try:
                        self.storage_backend.save_run(conversation_results)
                    except StorageError as e:
                        logger.warning("Failed to save results to storage: %s", e)
                results.extend(conversation_results)
            return results

    def _process_conversation(
        self, conv_data: EvaluationData
    ) -> list[EvaluationResult]:
        """Resolve driver and process a single conversation."""
        driver, is_per_conversation = self._resolve_driver_for_conversation(conv_data)
        try:
            return self.conversation_processor.process_conversation(conv_data, driver)
        finally:
            if is_per_conversation:
                driver.close()

    def _save_amended_data(
        self,
        evaluation_data: list[EvaluationData],
        dataset_metadata: Optional["DatasetMetadata"] = None,
    ) -> None:
        """Save amended evaluation data with API amendments to output directory."""
        if not self.original_data_path:
            logger.warning("No original data path available, cannot save amended data")
            return

        try:
            amended_file = save_evaluation_data(
                evaluation_data,
                self.original_data_path,
                self.output_dir,
                dataset_metadata=dataset_metadata,
            )
            if amended_file:
                logger.info("Amended data saved: %s", amended_file)
                logger.info(
                    "To use amended data without new API calls, "
                    "disable the API call using system config & "
                    "replace the original evaluation data file with the amended file"
                )
        except Exception as e:  # pylint: disable=broad-exception-caught
            # Don't fail the evaluation if saving fails
            logger.warning("Failed to save amended data: %s", e)

    def close(self) -> None:
        """Clean up resources.

        Uses a lock to serialize litellm cache teardown across concurrent
        pipelines, since ``litellm.cache`` is process-global state.
        """
        self._default_driver.close()

        self.storage_backend.close()

        with litellm_state_lock:
            cache = litellm.cache
            if cache is not None:
                try:
                    # Use getattr to call untyped third-party method
                    disconnect = cast(
                        Callable[[], Coroutine[Any, Any, object]], cache.disconnect
                    )
                    asyncio.run(disconnect())
                except (AttributeError, RuntimeError, OSError, TypeError):
                    logger.debug("litellm cache disconnect raised; ignoring")
                litellm.cache = None
