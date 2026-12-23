"""Agent configuration models for the evaluation framework."""

import logging
import os
from typing import Annotated, Any, Literal, Optional

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from lightspeed_evaluation.core.constants import (
    DEFAULT_API_BASE,
    DEFAULT_API_NUM_RETRIES,
    DEFAULT_API_SSL_CERT_FILE,
    DEFAULT_API_SSL_VERIFY,
    DEFAULT_API_TIMEOUT,
    DEFAULT_API_VERSION,
    DEFAULT_ENDPOINT_TYPE,
    SUPPORTED_AGENT_TYPES,
    SUPPORTED_ENDPOINT_TYPES,
)
from lightspeed_evaluation.core.models.utils import normalize_string_list
from lightspeed_evaluation.core.system.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


class MCPServerConfig(BaseModel):
    """Configuration for a single MCP server authentication."""

    model_config = ConfigDict(extra="forbid")

    env_var: str = Field(
        ...,
        min_length=1,
        description="Environment variable containing the token/key",
    )
    header_name: Optional[str] = Field(
        default=None,
        description="Custom header name (optional, defaults to 'Authorization')",
    )


class MCPHeadersConfig(BaseModel):
    """Configuration for MCP headers functionality."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Enable MCP headers functionality",
    )
    servers: dict[str, MCPServerConfig] = Field(
        default_factory=dict,
        description="MCP server configurations",
    )

    @model_validator(mode="after")
    def _validate_env_vars_when_enabled(self) -> "MCPHeadersConfig":
        """Validate that environment variables are set when MCP headers are enabled."""
        if self.enabled and self.servers:
            missing_vars = []
            for server_name, server_config in self.servers.items():
                if not os.getenv(server_config.env_var):
                    missing_vars.append(f"{server_name}: {server_config.env_var}")

            if missing_vars:
                missing_list = ", ".join(missing_vars)
                msg = (
                    "MCP headers are enabled but required environment "
                    "variables are not set: "
                    f"{missing_list}"
                )
                raise ValueError(msg)

        return self


class HttpApiBaseFields(BaseModel):
    """Shared HTTP API connection fields.

    Base class for both ``HttpApiAgentConfig`` (agents layer) and
    ``APIConfig`` (legacy api: block) to avoid duplicate field definitions.
    """

    model_config = ConfigDict(extra="forbid")

    api_base: str = Field(
        default=DEFAULT_API_BASE,
        description="Base URL for API requests (without version)",
    )
    ssl_verify: bool = Field(
        default=DEFAULT_API_SSL_VERIFY,
        description="Verify SSL certificates for OLS/HTTP-agent HTTPS connections",
    )
    ssl_cert_file: Optional[str] = Field(
        default=DEFAULT_API_SSL_CERT_FILE,
        description="Path to custom CA certificate file for SSL verification",
    )
    version: str = Field(
        default=DEFAULT_API_VERSION, description="API version (e.g., v1, v2)"
    )
    endpoint_type: str = Field(
        default=DEFAULT_ENDPOINT_TYPE,
        description="API endpoint type (streaming / query / infer)",
    )
    auto_approve: Optional[bool] = Field(
        default=None,
        description="Automatically approve all OLS tool requests on the streaming endpoint",
    )
    timeout: int = Field(
        default=DEFAULT_API_TIMEOUT, ge=1, description="Request timeout in seconds"
    )
    provider: Optional[str] = Field(default=None, description="LLM provider for API")
    model: Optional[str] = Field(default=None, description="LLM model for API")
    no_tools: Optional[bool] = Field(
        default=None,
        description=(
            "Deprecated: use extra_request_params.no_tools instead. "
            "Disable tool usage in API calls."
        ),
    )
    system_prompt: Optional[str] = Field(
        default=None, description="System prompt for API calls"
    )
    extra_request_params: Optional[dict[str, Any]] = Field(default=None)
    cache_dir: Optional[str] = Field(
        default=None,
        description="Location of cached API queries",
    )
    cache_enabled: bool = Field(
        default=True, description="Is caching of API queries enabled?"
    )
    num_retries: int = Field(
        default=DEFAULT_API_NUM_RETRIES,
        ge=0,
        description="Maximum number of retry attempts for 429 errors",
    )

    @field_validator("endpoint_type")
    @classmethod
    def validate_endpoint_type(cls, v: str) -> str:
        """Validate endpoint type is supported."""
        if v not in SUPPORTED_ENDPOINT_TYPES:
            raise ValueError(f"Endpoint type must be one of {SUPPORTED_ENDPOINT_TYPES}")
        return v

    @model_validator(mode="after")
    def validate_auto_approve(self) -> "HttpApiBaseFields":
        """Warn when OLS tool approval is configured for another endpoint."""
        if self.auto_approve is not None and self.endpoint_type != "streaming":
            logger.warning(
                "auto_approve is ignored for endpoint_type=%s; "
                "only the streaming endpoint supports OLS tool approval",
                self.endpoint_type,
            )
        return self

    @model_validator(mode="after")
    def validate_ssl_cert_file(self) -> "HttpApiBaseFields":
        """Validate SSL certificate file exists when this level enables verification.

        Shared defaults (``agents.default.agent_config``) are unknown here, so
        the check is skipped when ``ssl_verify`` was not explicitly set on this
        model; the effective value is re-validated when the merged agent
        configuration is validated by the driver.
        """
        if (
            "ssl_verify" in self.model_fields_set
            and self.ssl_verify
            and self.ssl_cert_file is not None
        ):
            cert_path = os.path.expandvars(os.path.expanduser(self.ssl_cert_file))
            if not os.path.isfile(cert_path):
                raise ValueError(
                    f"SSL certificate file not found: '{cert_path}'. "
                    f"Original path: '{self.ssl_cert_file}'. "
                    "Please provide a valid path to a CA certificate file "
                    "or set ssl_cert_file to null."
                )
        return self

    @model_validator(mode="before")
    @classmethod
    def _warn_deprecated_no_tools(cls, data: Any) -> Any:
        """Emit a deprecation warning when no_tools is set at the top level."""
        if not isinstance(data, dict):
            return data
        no_tools = data.get("no_tools")
        if no_tools is not None:
            logger.warning(
                "no_tools is deprecated as a top-level field. "
                "Set it inside extra_request_params instead: "
                "extra_request_params: {no_tools: %s}",
                no_tools,
            )
            extra = dict(data.get("extra_request_params") or {})
            extra["no_tools"] = no_tools
            data = {**data, "extra_request_params": extra}
        return data


class AgentBaseConfig(BaseModel):
    """Common fields shared by all agent configurations."""

    model_config = ConfigDict(extra="forbid")

    description: Optional[str] = Field(
        default=None,
        description="Human-readable description of this agent",
    )

    trace_source: Optional[str] = Field(
        default=None,
        description=(
            "Trace source name from the system trace_sources registry that "
            "captures traces for this agent; 'none' explicitly disables "
            "capture. Absent inherits the default agent config value."
        ),
    )


class HttpApiAgentConfig(HttpApiBaseFields, AgentBaseConfig):
    """Configuration for an HTTP API agent."""

    type: Literal["http_api"] = Field(
        default="http_api", description="Agent type identifier"
    )
    mcp_headers: Optional[MCPHeadersConfig] = Field(
        default=None,
        description="MCP headers configuration for authentication",
    )


class OpenshiftAgenticRunAgentConfig(AgentBaseConfig):
    """Configuration for an AgenticRun CRD-based agent."""

    type: Literal["openshift_agentic_run"] = "openshift_agentic_run"
    namespace: str = Field(
        ...,
        min_length=1,
        pattern=r"\S+",
        description="Kubernetes namespace containing AgenticRun resources",
    )
    agent_ref: Optional[str] = Field(
        default=None,
        min_length=1,
        pattern=r"^\S+$",
        description="Name of the Agent CR on the cluster to use for all stages",
    )
    auto_approve: bool = True
    cleanup_openshift_agentic_runs: bool = True
    timeout: int = Field(default=900, gt=0)
    cli_timeout: int = Field(default=30, gt=0)
    poll_interval: int = Field(default=2, gt=0)
    cache_dir: Optional[str] = Field(
        default=None,
        description="Location of cached API queries",
    )
    cache_enabled: bool = Field(
        default=True, description="Is caching of API queries enabled?"
    )

    # Type alias for all agent config types; extend by adding new


# config classes to support additional agent types.
AgentDefinition = HttpApiAgentConfig | OpenshiftAgenticRunAgentConfig


class AgentDefaultConfig(BaseModel):
    """Default agent selection and shared configuration."""

    model_config = ConfigDict(extra="forbid")

    agent: Optional[
        Annotated[
            list[str],
            BeforeValidator(lambda v: normalize_string_list(v, "Agent names")),
        ]
    ] = Field(
        default=None,
        min_length=1,
        description="Agent name(s) to evaluate against",
    )

    agent_config: Optional[dict[str, Any]] = Field(
        default=None,
        description="Shared default agent config overrides applied to all agents",
    )

    repeat: int = Field(
        default=1,
        gt=0,
        description="Number of times to run each agent evaluation",
    )
    parallel: bool = Field(
        default=False,
        description="Run agent evaluations in parallel",
    )


class AgentsConfig(BaseModel):
    """Top-level agents configuration container.

    Parses a flat YAML namespace where ``default`` is a reserved key holding
    shared config and agent selection, and all other keys with a ``type`` field
    are agent definitions.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Enable agent-based API calls instead of using pre-filled data",
    )
    default: AgentDefaultConfig = Field(default_factory=AgentDefaultConfig)
    agents: dict[str, AgentDefinition] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def extract_agent_definitions(cls, data: Any) -> Any:
        """Extract named agent definitions from the flat YAML namespace."""
        if not isinstance(data, dict):
            return data

        data = dict(data)
        agents: dict[str, Any] = {}
        default_data = data.pop("default", {})
        remaining: dict[str, Any] = {}

        for key, value in data.items():
            if key == "agents":
                agents.update(value)
            elif isinstance(value, dict) and "type" in value:
                agents[key] = value
            else:
                remaining[key] = value

        result: dict[str, Any] = {"default": default_data, "agents": agents}
        result.update(remaining)
        return result

    @model_validator(mode="after")
    def validate_agent_types(self) -> "AgentsConfig":
        """Validate that all agent definitions have supported types."""
        for name, agent_def in self.agents.items():
            if agent_def.type not in SUPPORTED_AGENT_TYPES:
                raise ConfigurationError(
                    f"Agent '{name}' has unsupported type '{agent_def.type}'. "
                    f"Supported types: {SUPPORTED_AGENT_TYPES}"
                )
        return self

    def resolve_agent_config(
        self,
        agent_name: Optional[str] = None,
        agent_config_override: Optional[dict[str, Any]] = None,
    ) -> tuple[str, dict[str, Any]]:
        """Resolve final agent configuration from the 3-level priority chain.

        Per-key merge in ascending priority order — higher levels override
        matching keys while non-overlapping keys from lower levels survive:

        1. ``default.agent_config`` (fallback for fields unset on agent)
        2. Explicit fields in the selected agent definition
        3. ``agent_config_override`` from eval data (highest priority)

        Typed model defaults remain available when no configuration layer sets
        a field.

        Args:
            agent_name: Explicit agent name. Falls back to first agent in
                default.agent list.
            agent_config_override: Per-evaluation config overrides (highest priority).

        Returns:
            Tuple of (agent_name, merged_config_dict).

        Raises:
            ConfigurationError: If no agent can be resolved or agent not found.
        """
        default_agents = self.default.agent or []
        if agent_name:
            name = agent_name
        elif default_agents:
            if len(default_agents) > 1:
                logger.warning(
                    "Multi-agent evaluation not yet implemented. "
                    "Using first agent: %s",
                    default_agents[0],
                )
            name = default_agents[0]
        else:
            name = None
        if name is None:
            raise ConfigurationError(
                "No agent specified and no default agent configured"
            )

        if name not in self.agents:
            raise ConfigurationError(
                f"Agent '{name}' not found in agents configuration. "
                f"Available agents: {list(self.agents.keys())}"
            )

        agent_def = self.agents[name]

        base_config = agent_def.model_dump()
        effective = dict(self.default.agent_config or {})
        effective.update(agent_def.model_dump(include=agent_def.model_fields_set))
        effective.update(agent_config_override or {})
        base_config.update(effective)

        return name, base_config
