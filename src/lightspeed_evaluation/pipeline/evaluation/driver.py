"""Agent driver implementations for evaluation pipeline."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
import uuid
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, Optional, cast

from lightspeed_evaluation.core.api import APIClient
from lightspeed_evaluation.core.models import (
    APIConfig,
    HttpApiAgentConfig,
    OpenshiftAgenticRunAgentConfig,
    TurnData,
)
from lightspeed_evaluation.core.openshift_agentic_run import derive_phase
from lightspeed_evaluation.core.system.exceptions import ConfigurationError
from lightspeed_evaluation.pipeline.evaluation.amender import APIDataAmender
from lightspeed_evaluation.pipeline.evaluation.cli import KubeCLI
from lightspeed_evaluation.pipeline.evaluation.openshift_agentic_run_amender import (
    OpenshiftAgenticRunAmender,
)

logger = logging.getLogger(__name__)


class AgentDriver(ABC):
    """Abstract driver interface for agent execution."""

    def __init__(self, config: dict[str, Any], *, enabled: bool = True) -> None:
        """Initialize the driver with validated config."""
        self._enabled = enabled
        self._config = self.validate_config(config)

    @abstractmethod
    def execute_turn(
        self, turn_data: TurnData, conversation_id: Optional[str] = None
    ) -> tuple[Optional[str], Optional[str]]:
        """Execute a single turn and amend data in place.

        Returns:
            Tuple of (error_message, updated_conversation_id).
        """

    @abstractmethod
    def validate_config(self, config: dict[str, Any]) -> Any:
        """Validate agent configuration and return driver-specific parsed config."""

    def close(self) -> None:
        """Release any resources held by the driver."""

    @property
    def enabled(self) -> bool:
        """Whether the driver should execute."""
        return self._enabled


class HttpApiDriver(AgentDriver):
    """Driver that enriches turn data via the HTTP API."""

    def __init__(self, config: dict[str, Any], *, enabled: bool = True) -> None:
        """Initialize the HTTP API driver with validated config."""
        super().__init__(config, enabled=enabled)
        self._api_client = (
            self._create_api_client(cast(HttpApiAgentConfig, self._config))
            if enabled
            else None
        )
        self._amender = APIDataAmender(self._api_client) if self._api_client else None

    def execute_turn(
        self, turn_data: TurnData, conversation_id: Optional[str] = None
    ) -> tuple[Optional[str], Optional[str]]:
        """Execute the HTTP API driver for a single turn.

        Returns:
            Tuple of (error_message, updated_conversation_id).
        """
        if not self._enabled or self._amender is None:
            return None, conversation_id
        return self._amender.amend_single_turn(turn_data, conversation_id)

    def validate_config(self, config: dict[str, Any]) -> HttpApiAgentConfig:
        """Validate HTTP API driver configuration."""
        return HttpApiAgentConfig.model_validate(config)

    def close(self) -> None:
        """Close the underlying API client."""
        if self._api_client:
            self._api_client.close()

    def _create_api_client(self, config: HttpApiAgentConfig) -> Optional[APIClient]:
        # Exclude fields present on HttpApiAgentConfig but absent on APIConfig
        # so new metadata fields (e.g. description) never leak into API calls.
        exclude = set(config.model_fields) - set(APIConfig.model_fields)
        api_config = APIConfig.model_validate(config.model_dump(exclude=exclude))
        return APIClient(api_config)


# ---------------------------------------------------------------------------
# OpenShift AgenticRun driver — CRD-based agent lifecycle via oc/kubectl CLI
# ---------------------------------------------------------------------------


class TerminalOutcome(StrEnum):
    """Terminal outcomes for an AgenticRun CR lifecycle.

    These are driver-level labels, not CRD API values. The CRD exposes
    conditions with statuses that the driver interprets:

    - Analyzed:  True = analysis succeeded, False = failed, Unknown = in progress
    - Executed:  True = execution succeeded, False = failed, Unknown = in progress
    - Verified:  True = verification passed, False = failed, Unknown = in progress
    - Denied:    True = user denied a step (terminal)
    - Escalated: True = escalation complete (terminal), False = failed, Unknown = in progress

    Verification failure now escalates directly (no retry mechanism).
    """

    COMPLETED = "Completed"
    FAILED = "Failed"
    DENIED = "Denied"
    ESCALATED = "Escalated"


CRD_GROUP = "agentic.openshift.io"
CRD_VERSION = "v1alpha1"
CRD_KIND = "AgenticRun"
CRD_PLURAL = "agenticruns"
CRD_API_VERSION = f"{CRD_GROUP}/{CRD_VERSION}"


class OpenshiftAgenticRunDriver(AgentDriver):
    """Driver that manages AgenticRun CR lifecycle via oc/kubectl CLI."""

    def __init__(self, config: dict[str, Any], *, enabled: bool = True) -> None:
        """Initialize the OpenShift agentic run driver."""
        super().__init__(config, enabled=enabled)
        self._cli = self._resolve_cli()
        self._kube_cli = KubeCLI(
            cli_path=self._cli,
            namespace=self._config.namespace,
            timeout=self._config.cli_timeout,
        )
        self._amender = OpenshiftAgenticRunAmender(self._kube_cli)

    def validate_config(self, config: dict[str, Any]) -> OpenshiftAgenticRunAgentConfig:
        """Validate OpenShift agentic run driver configuration."""
        if "auto_approve" in config and config["auto_approve"] is None:
            raise ConfigurationError(
                "openshift_agentic_run auto_approve must be true or false; "
                "null is supported only for HTTP agents"
            )
        parsed = OpenshiftAgenticRunAgentConfig.model_validate(config)
        if self._enabled and not shutil.which("oc") and not shutil.which("kubectl"):
            raise ConfigurationError("Neither 'oc' nor 'kubectl' found on PATH")
        return parsed

    def execute_turn(
        self, turn_data: TurnData, conversation_id: Optional[str] = None
    ) -> tuple[Optional[str], Optional[str]]:
        """Execute an AgenticRun CR lifecycle for a single turn."""
        # AgenticRun CR lifecycle:
        # 1. Build AgenticRun CR from TurnData fields
        # 2. Apply CR to cluster via oc/kubectl
        # 3. Poll status — read .status.conditions each interval
        # 4. Auto-approve — create AgenticRunApproval when Analyzed=True
        # 5. Terminal detection — break on completed/failed/denied/escalated
        # 6. Amend TurnData — set response and openshift_agentic_run_status in-place
        # 7. Cleanup — delete AgenticRun CR if cleanup_openshift_agentic_runs enabled
        suffix = uuid.uuid4().hex[:8]
        safe_id = (
            re.sub(r"[^a-z0-9-]", "", conversation_id.lower())[:50]
            if conversation_id
            else ""
        )
        cr_name = f"eval-{safe_id}-{suffix}" if safe_id else f"eval-{suffix}"
        self._apply_config_overrides(turn_data)
        openshift_agentic_run_spec = turn_data.openshift_agentic_run_spec or {}
        manifest = self._build_agentic_run_cr(turn_data, cr_name)
        deadline = time.monotonic() + self._config.timeout

        result = self._apply(manifest)
        if result.returncode != 0:
            return (
                f"Failed to apply AgenticRun CR: {result.stderr.strip()}",
                None,
            )

        if self._config.auto_approve:
            err = self._approve_when_ready(
                cr_name, openshift_agentic_run_spec, deadline
            )
            if err:
                self._cleanup(cr_name)
                return (err, None)

        outcome: Optional[TerminalOutcome] = None
        status_dict: dict[str, Any] = {}

        while time.monotonic() < deadline:
            time.sleep(self._config.poll_interval)
            status_dict, err = self._get_status(cr_name)
            if err:
                self._cleanup(cr_name)
                return (err, None)
            conditions = status_dict.get("conditions", [])

            outcome = self._is_terminal(conditions, openshift_agentic_run_spec)
            if outcome is not None:
                break
        else:
            self._cleanup(cr_name)
            return (
                f"Timeout after {self._config.timeout}s for '{cr_name}'",
                None,
            )

        self._amend_turn_data(turn_data, status_dict)
        self._cleanup(cr_name)
        logger.info("AgenticRun '%s' reached terminal state: %s", cr_name, outcome)

        # Analysis failure means the agent never produced usable output —
        # treat as ERROR so the pipeline skips the LLM judge.
        # Later stages (execution/verification) may fail but still have
        # evaluable content, so only gate on analysis here.
        # Pending: revisit when expected-failure-phase support is added
        # (scenarios where Failed is an acceptable outcome).
        if outcome == TerminalOutcome.FAILED and self._is_analysis_failed(status_dict):
            fail_reason = self._extract_failure_reason(status_dict)
            return (
                f"AgenticRun '{cr_name}' analysis failed: {fail_reason}",
                None,
            )

        return (None, None)

    @staticmethod
    def _is_analysis_failed(status_dict: dict[str, Any]) -> bool:
        """Return True when the Analyzed condition has status False."""
        for cond in status_dict.get("conditions", []):
            if isinstance(cond, dict) and cond.get("type") == "Analyzed":
                return cond.get("status") == "False"
        return False

    @staticmethod
    def _extract_failure_reason(status_dict: dict[str, Any]) -> str:
        """Extract failure reason from the Analyzed condition."""
        for cond in status_dict.get("conditions", []):
            if (
                isinstance(cond, dict)
                and cond.get("type") == "Analyzed"
                and cond.get("status") == "False"
            ):
                message = cond.get("message", "")
                if message:
                    return message
        return "unknown — check response for details"

    def _apply_config_overrides(self, turn_data: TurnData) -> None:
        """Enrich turn_data spec with agent config overrides."""
        if not self._config.agent_ref:
            return
        spec = turn_data.openshift_agentic_run_spec
        if spec is None:
            spec = {}
            turn_data.openshift_agentic_run_spec = spec
        for stage in ("analysis", "execution", "verification"):
            if stage in spec and isinstance(spec[stage], dict):
                spec[stage]["agent"] = self._config.agent_ref

    def _amend_turn_data(
        self, turn_data: TurnData, status_dict: dict[str, Any]
    ) -> None:
        """Amend turn data from OpenShift agentic run status, with fallback on amender failure."""
        amend_err = self._amender.amend(turn_data, status_dict)
        if amend_err:
            logger.warning("OpenshiftAgenticRunAmender failed: %s", amend_err)
            if not turn_data.response:
                turn_data.response = self._extract_summary(status_dict)
            if not turn_data.openshift_agentic_run_status:
                turn_data.openshift_agentic_run_status = status_dict

    @staticmethod
    def _resolve_cli() -> str:
        """Resolve oc or kubectl binary path."""
        return shutil.which("oc") or shutil.which("kubectl") or ""

    def _apply(self, manifest: dict[str, Any]) -> subprocess.CompletedProcess[str]:
        """Apply a CR manifest via stdin."""
        return self._kube_cli.apply(manifest)

    def _get_status(self, cr_name: str) -> tuple[dict[str, Any], Optional[str]]:
        """Get AgenticRun CR status."""
        cr, err = self._kube_cli.get_resource(CRD_PLURAL, cr_name)
        if err:
            return {}, f"Failed to get status for '{cr_name}': {err}"
        return cr.get("status", {}), None

    def _delete(self, cr_name: str) -> None:
        """Delete an AgenticRun CR."""
        self._kube_cli.delete(CRD_PLURAL, cr_name)

    def _cleanup(self, cr_name: str) -> None:
        """Delete the AgenticRun CR if cleanup is enabled."""
        if not self._config.cleanup_openshift_agentic_runs:
            return
        try:
            self._delete(cr_name)
            logger.info("Cleaned up AgenticRun CR '%s'", cr_name)
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("Failed to clean up AgenticRun CR '%s': %s", cr_name, exc)

    def _build_agentic_run_cr(
        self, turn_data: TurnData, cr_name: str
    ) -> dict[str, Any]:
        """Build AgenticRun CR manifest from TurnData."""
        spec: dict[str, Any] = {"request": turn_data.query}
        if turn_data.openshift_agentic_run_spec:
            spec.update(turn_data.openshift_agentic_run_spec)
        spec.setdefault("analysis", {})
        return {
            "apiVersion": CRD_API_VERSION,
            "kind": CRD_KIND,
            "metadata": {
                "name": cr_name,
                "namespace": self._config.namespace,
            },
            "spec": spec,
        }

    def _build_approval_cr(
        self, cr_name: str, openshift_agentic_run_spec: dict[str, Any]
    ) -> dict[str, Any]:
        """Build AgenticRunApproval CR manifest."""
        analysis_params: dict[str, Any] = {}
        if "analysis" in openshift_agentic_run_spec and isinstance(
            openshift_agentic_run_spec["analysis"], dict
        ):
            agent = openshift_agentic_run_spec["analysis"].get("agent")
            if agent:
                analysis_params["agent"] = agent
        if not analysis_params:
            analysis_params["agent"] = "default"

        stages: list[dict[str, Any]] = [
            {"type": "Analysis", "decision": "Approved", "analysis": analysis_params},
        ]
        if "execution" in openshift_agentic_run_spec:
            exec_params: dict[str, Any] = {"option": 0}
            if isinstance(openshift_agentic_run_spec["execution"], dict):
                agent = openshift_agentic_run_spec["execution"].get("agent")
                if agent:
                    exec_params["agent"] = agent
            stages.append(
                {
                    "type": "Execution",
                    "decision": "Approved",
                    "execution": exec_params,
                }
            )
        if "verification" in openshift_agentic_run_spec:
            verif_params: dict[str, Any] = {}
            if isinstance(openshift_agentic_run_spec["verification"], dict):
                agent = openshift_agentic_run_spec["verification"].get("agent")
                if agent:
                    verif_params["agent"] = agent
            if not verif_params:
                verif_params["agent"] = "default"
            stages.append(
                {
                    "type": "Verification",
                    "decision": "Approved",
                    "verification": verif_params,
                }
            )
        return {
            "apiVersion": CRD_API_VERSION,
            "kind": "AgenticRunApproval",
            "metadata": {
                "name": cr_name,
                "namespace": self._config.namespace,
            },
            "spec": {"stages": stages},
        }

    def _approve_when_ready(
        self,
        cr_name: str,
        openshift_agentic_run_spec: dict[str, Any],
        deadline: float,
    ) -> Optional[str]:
        """Wait for AgenticRun CR to exist on the cluster, then approve all stages."""
        while time.monotonic() < deadline:
            _, err = self._get_status(cr_name)
            if err is None:
                break
            time.sleep(self._config.poll_interval)
        else:
            return f"AgenticRun '{cr_name}' not found before turn deadline"

        approval = self._build_approval_cr(cr_name, openshift_agentic_run_spec)
        result = self._apply(approval)
        if result.returncode != 0:
            return f"Failed to apply AgenticRunApproval: {result.stderr.strip()}"
        return None

    _PHASE_TO_OUTCOME: dict[str, TerminalOutcome] = {
        "Completed": TerminalOutcome.COMPLETED,
        "Failed": TerminalOutcome.FAILED,
        "Denied": TerminalOutcome.DENIED,
        "Escalated": TerminalOutcome.ESCALATED,
    }

    @staticmethod
    def _is_terminal(
        conditions: list[dict[str, Any]], openshift_agentic_run_spec: dict[str, Any]
    ) -> Optional[TerminalOutcome]:
        """Check if conditions indicate a terminal state."""
        phase = derive_phase(
            conditions, openshift_agentic_run_spec=openshift_agentic_run_spec or None
        )
        return OpenshiftAgenticRunDriver._PHASE_TO_OUTCOME.get(phase)

    @staticmethod
    def _extract_summary(status_dict: dict[str, Any]) -> str:
        """Extract a human-readable summary from analysis results.

        Degraded fallback: only called when OpenshiftAgenticRunAmender.amend() fails.
        Reads only condition messages, ignoring openshift_agentic_run_results and child
        Result CRs (analysis/execution/verification). The full rich summary
        is built by OpenshiftAgenticRunAmender.build_summary() in the happy path.
        """
        conditions = status_dict.get("conditions", [])
        messages = [c["message"] for c in conditions if c.get("message")]
        return "; ".join(messages) if messages else "No summary available"
