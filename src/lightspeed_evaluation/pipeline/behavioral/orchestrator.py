"""NxM evaluation orchestrator.

Runs M agent configurations x N repeats, saving results independently
per run. Each run calls the pipeline directly with a cloned config
targeting one agent.
"""

import copy
import logging
import multiprocessing
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

from lightspeed_evaluation.core.models import EvaluationData, SystemConfig
from lightspeed_evaluation.core.models.data import DatasetMetadata
from lightspeed_evaluation.core.system import ConfigLoader
from lightspeed_evaluation.core.system.exceptions import (
    ConfigurationError,
    DataValidationError,
)
from lightspeed_evaluation.pipeline.behavioral.comparison import compare_agents
from lightspeed_evaluation.pipeline.behavioral.consolidation import consolidate
from lightspeed_evaluation.pipeline.behavioral.loader import load_run_data
from lightspeed_evaluation.pipeline.behavioral.models import (
    EvalMetadata,
    EvalReport,
    RunContext,
    RunResult,
    RunSummary,
)
from lightspeed_evaluation.pipeline.behavioral.report import (
    save_agent_report,
    save_report,
)
from lightspeed_evaluation.pipeline.evaluation import EvaluationPipeline

if TYPE_CHECKING:
    from lightspeed_evaluation.core.models.data import EvaluationResult

logger = logging.getLogger(__name__)


def run(
    system_config: SystemConfig,
    evaluation_data: list[EvaluationData],
    output_base: str,
    *,
    original_data_path: Optional[str] = None,
    dataset_metadata_dict: Optional[dict[str, Any]] = None,
) -> list[RunResult]:
    """Run NxM evaluation matrix.

    Args:
        system_config: System configuration with agents, repeat, parallel.
        evaluation_data: Conversation groups to evaluate.
        output_base: Base output directory.
        original_data_path: Path to original eval data file.
        dataset_metadata_dict: Serialized dataset metadata to pass through.

    Returns:
        List of RunResult with metadata per run.
    """
    agents_config = system_config.agents
    if agents_config is None or not agents_config.default.agent:
        logger.warning("No agents configured, nothing to orchestrate")
        return []

    default_agents = agents_config.default.agent
    repeat = agents_config.default.repeat
    parallel = agents_config.default.parallel
    all_agents = _build_agent_set(default_agents, evaluation_data)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    run_matrix = [(agent, i) for agent in all_agents for i in range(1, repeat + 1)]
    if not run_matrix:
        logger.warning("No runs to execute")
        return []

    logger.info(
        "Starting NxM evaluation: %d agents x %d repeats = %d runs",
        len(all_agents),
        repeat,
        len(run_matrix),
    )

    contexts = _build_run_contexts(
        system_config,
        evaluation_data,
        {
            "default_agents": default_agents,
            "run_matrix": run_matrix,
            "output_base": output_base,
            "timestamp": timestamp,
            "original_data_path": original_data_path,
            "dataset_metadata_dict": dataset_metadata_dict,
        },
    )

    if parallel and len(contexts) > 1:
        _warn_resource_usage(len(contexts), system_config)
        results = _run_parallel(contexts)
    else:
        results = _run_sequential(contexts)

    succeeded = sum(1 for r in results if r.success)
    logger.info(
        "NxM evaluation complete: %d/%d succeeded, %d failed",
        succeeded,
        len(results),
        len(results) - succeeded,
    )

    if results:
        _build_and_save_report(
            results, os.path.join(output_base, f"eval_{timestamp}"), repeat, timestamp
        )

    return results


def _build_agent_set(
    default_agents: list[str],
    evaluation_data: list[EvaluationData],
) -> list[str]:
    """Build deduplicated agent set from config defaults + eval data overrides."""
    agents: dict[str, None] = {}
    for agent in default_agents:
        agents[agent] = None
    for conv in evaluation_data:
        if conv.agent:
            for agent in conv.agent:
                agents[agent] = None
    return list(agents.keys())


def _build_run_contexts(
    system_config: SystemConfig,
    evaluation_data: list[EvaluationData],
    run_params: dict[str, Any],
) -> list[RunContext]:
    """Build serializable RunContext for each run in the matrix.

    Args:
        system_config: System configuration to serialize.
        evaluation_data: Conversation groups to serialize.
        run_params: Dict with keys: default_agents, run_matrix,
            output_base, timestamp, original_data_path.
    """
    config_dict = system_config.model_dump()
    if system_config.agents is not None:
        # Preserve explicit fields so model defaults cannot override shared settings.
        config_dict["agents"]["agents"] = {
            name: agent.model_dump(include=agent.model_fields_set | {"type"})
            for name, agent in system_config.agents.agents.items()
        }
    eval_data_dicts = [conv.model_dump() for conv in evaluation_data]
    output_base = run_params["output_base"]
    timestamp = run_params["timestamp"]
    run_matrix = run_params["run_matrix"]

    return [
        RunContext(
            config_dict=config_dict,
            eval_data_dicts=eval_data_dicts,
            default_agents=run_params["default_agents"],
            agent_name=agent,
            run_index=idx,
            run_output_dir=os.path.join(
                output_base, f"eval_{timestamp}", agent, f"run_{idx}"
            ),
            extra={
                "original_data_path": run_params.get("original_data_path"),
                "dataset_metadata_dict": run_params.get("dataset_metadata_dict"),
            },
        )
        for agent, idx in run_matrix
    ]


def _filter_conversations(
    evaluation_data: list[EvaluationData],
    agent_name: str,
    default_agents: list[str],
) -> list[EvaluationData]:
    """Filter conversations that should participate in this agent's run."""
    return [
        conv for conv in evaluation_data if agent_name in (conv.agent or default_agents)
    ]


def _clone_config_for_run(
    config_dict: dict[str, Any],
    agent_name: str,
    disable_cache: bool,
    run_output_dir: str,
) -> dict[str, Any]:
    """Clone config dict and set the target agent as the sole default."""
    cloned = copy.deepcopy(config_dict)
    cloned["agents"]["default"]["agent"] = [agent_name]

    agent_defs = cloned.get("agents", {}).get("agents", {})
    if disable_cache and agent_name in agent_defs:
        agent_def = agent_defs[agent_name]
        if isinstance(agent_def, dict):
            agent_def["cache_enabled"] = False

    storage = cloned.get("storage", [])
    has_file_backend = any(
        isinstance(s, dict) and s.get("type") == "file" for s in storage
    )
    if not has_file_backend:
        storage.append({"type": "file", "output_dir": run_output_dir})
        cloned["storage"] = storage

    return cloned


def _run_sequential(contexts: list[RunContext]) -> list[RunResult]:
    """Execute runs sequentially."""
    results: list[RunResult] = []
    total = len(contexts)

    for idx, ctx in enumerate(contexts, 1):
        result = _run_single(ctx)
        results.append(result)
        status = "OK" if result.success else "FAILED"
        logger.info(
            "[%d/%d] %s/run_%d %s", idx, total, ctx.agent_name, ctx.run_index, status
        )

    return results


def _run_parallel(contexts: list[RunContext]) -> list[RunResult]:
    """Execute runs in parallel using ProcessPoolExecutor."""
    max_workers = max(1, multiprocessing.cpu_count() - 1)
    results: list[RunResult] = []
    completed = 0
    total = len(contexts)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_ctx = {executor.submit(_run_single, ctx): ctx for ctx in contexts}

        for future in as_completed(future_to_ctx):
            ctx = future_to_ctx[future]
            completed += 1
            try:
                result = future.result()
                results.append(result)
                status = "OK" if result.success else "FAILED"
            except (ConfigurationError, DataValidationError):
                raise
            except Exception:  # pylint: disable=broad-exception-caught
                results.append(
                    RunResult(
                        agent_name=ctx.agent_name,
                        run_index=ctx.run_index,
                        output_dir="",
                        success=False,
                        error=traceback.format_exc(),
                    )
                )
                status = "ERROR"

            logger.info(
                "[%d/%d] %s/run_%d %s",
                completed,
                total,
                ctx.agent_name,
                ctx.run_index,
                status,
            )

    return results


def _pin_conversations_to_agent(
    conversations: list[EvaluationData],
    agent_name: str,
) -> list[EvaluationData]:
    """Pin each conversation's agent list to the current run's agent.

    Conversations with multi-agent lists (e.g. agent: [model_a, model_c])
    are narrowed to just the current agent so the pipeline resolves the
    correct driver.
    """
    pinned: list[EvaluationData] = []
    for conv in conversations:
        if conv.agent and len(conv.agent) > 1:
            conv = conv.model_copy(update={"agent": [agent_name]})
        pinned.append(conv)
    return pinned


def _run_single(ctx: RunContext) -> RunResult:
    """Execute one evaluation run. Module-level for ProcessPoolExecutor pickling."""
    os.makedirs(ctx.run_output_dir, exist_ok=True)

    try:
        cloned_dict = _clone_config_for_run(
            ctx.config_dict,
            ctx.agent_name,
            disable_cache=ctx.run_index > 1,
            run_output_dir=ctx.run_output_dir,
        )
        config = SystemConfig.model_validate(cloned_dict)

        all_conversations = [
            EvaluationData.model_validate(d) for d in ctx.eval_data_dicts
        ]
        filtered = _filter_conversations(
            all_conversations, ctx.agent_name, ctx.default_agents
        )

        if not filtered:
            return RunResult(
                agent_name=ctx.agent_name,
                run_index=ctx.run_index,
                output_dir=ctx.run_output_dir,
                success=True,
                summary=RunSummary(),
            )

        pinned = _pin_conversations_to_agent(filtered, ctx.agent_name)

        extra = ctx.extra or {}
        dataset_metadata = None
        metadata_dict = extra.get("dataset_metadata_dict")
        if metadata_dict:
            dataset_metadata = DatasetMetadata.model_validate(metadata_dict)

        loader = ConfigLoader.from_config(config)
        pipeline = EvaluationPipeline(loader, ctx.run_output_dir)
        try:
            eval_results = pipeline.run_evaluation(
                pinned,
                original_data_path=extra.get("original_data_path"),
                dataset_metadata=dataset_metadata,
            )
        finally:
            pipeline.close()

        return RunResult(
            agent_name=ctx.agent_name,
            run_index=ctx.run_index,
            output_dir=ctx.run_output_dir,
            success=True,
            summary=_make_summary(eval_results),
        )

    except (ConfigurationError, DataValidationError):
        raise
    except Exception:  # pylint: disable=broad-exception-caught
        logger.error(
            "Run %s/run_%d failed: %s",
            ctx.agent_name,
            ctx.run_index,
            traceback.format_exc(),
        )
        return RunResult(
            agent_name=ctx.agent_name,
            run_index=ctx.run_index,
            output_dir=ctx.run_output_dir,
            success=False,
            error=traceback.format_exc(),
        )


def _make_summary(results: "list[EvaluationResult]") -> RunSummary:
    """Build summary from evaluation results.

    Judge/embedding tokens are summed per result (each metric has its own).
    API tokens are deduplicated per turn to avoid overcounting when a turn
    has multiple metrics.
    """
    seen_turns: set[tuple[str, str]] = set()
    agent_in = 0
    agent_out = 0
    latencies = []
    for r in results:
        turn_key = (r.conversation_group_id, r.turn_id or "")
        if turn_key not in seen_turns:
            seen_turns.add(turn_key)
            agent_in += r.api_input_tokens
            agent_out += r.api_output_tokens
            if r.agent_latency > 0:
                latencies.append(r.agent_latency)

    return RunSummary(
        total=len(results),
        passed=sum(1 for r in results if r.result == "PASS"),
        failed=sum(1 for r in results if r.result == "FAIL"),
        error=sum(1 for r in results if r.result == "ERROR"),
        skipped=sum(1 for r in results if r.result == "SKIPPED"),
        agent_input_tokens=agent_in,
        agent_output_tokens=agent_out,
        agent_latency=sum(latencies) / len(latencies) if latencies else 0.0,
        judge_input_tokens=sum(r.judge_llm_input_tokens for r in results),
        judge_output_tokens=sum(r.judge_llm_output_tokens for r in results),
        embedding_tokens=sum(r.embedding_tokens for r in results),
    )


def _build_and_save_report(
    results: list[RunResult],
    eval_dir: str,
    repeat: int,
    timestamp: str,
) -> None:
    """Consolidate results and save agent + eval reports.

    Wrapped in try/except — consolidation failure does not fail the evaluation.
    """
    try:
        by_agent: dict[str, list[RunResult]] = {}
        for rr in results:
            by_agent.setdefault(rr.agent_name, []).append(rr)

        consolidated = {}
        for agent_name, agent_results in by_agent.items():
            runs_data = []
            for rr in agent_results:
                if not rr.success or not rr.output_dir:
                    continue
                rd = load_run_data(rr.output_dir, rr.run_index)
                if rd is not None:
                    runs_data.append(rd)
                else:
                    logger.warning(
                        "Run %s/run_%d succeeded but output unreadable",
                        rr.agent_name,
                        rr.run_index,
                    )
            consolidated[agent_name] = consolidate(
                agent_name, runs_data, runs_requested=repeat
            )

        for agent_name, agent in consolidated.items():
            save_agent_report(agent, os.path.join(eval_dir, agent_name))

        comparable = {
            name: agent
            for name, agent in consolidated.items()
            if agent.runs_succeeded > 0
        }
        comparison = compare_agents(comparable)
        report = EvalReport(
            summary=EvalMetadata(
                timestamp=datetime.strptime(timestamp, "%Y%m%d_%H%M%S")
                .replace(tzinfo=UTC)
                .isoformat(),
                total_agents=len(consolidated),
                total_runs=len(results),
                repeat=repeat,
            ),
            agents=consolidated,
            comparison=comparison,
        )
        logger.info("Eval report: %s", save_report(report, eval_dir))
    except Exception:  # pylint: disable=broad-exception-caught
        logger.error("Failed to generate eval report: %s", traceback.format_exc())


def _warn_resource_usage(num_runs: int, config: SystemConfig) -> None:
    """Log warning if parallel runs may overwhelm the system."""
    max_threads = config.core.max_threads or 1
    cpu_count = multiprocessing.cpu_count()
    total_threads = num_runs * max_threads

    if total_threads > cpu_count * 2:
        logger.warning(
            "High resource usage: %d parallel runs x %d threads = "
            "%d total threads on %d CPUs. Consider reducing "
            "core.max_threads or the number of agents/repeats.",
            num_runs,
            max_threads,
            total_threads,
            cpu_count,
        )
