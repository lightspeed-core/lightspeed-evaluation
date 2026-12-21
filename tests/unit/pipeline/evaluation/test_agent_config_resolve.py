"""Tests for _resolve_eval_data_agent_config helper."""

from typing import Any

import pytest

from lightspeed_evaluation.core.models.agents import (
    AgentDefaultConfig,
    AgentsConfig,
    HttpApiAgentConfig,
    OpenshiftAgenticRunAgentConfig,
)
from lightspeed_evaluation.core.system.exceptions import ConfigurationError
from lightspeed_evaluation.pipeline.evaluation.driver import OpenshiftAgenticRunDriver
from lightspeed_evaluation.pipeline.evaluation.pipeline import (
    _resolve_eval_data_agent_config,
)


class TestResolveEvalDataAgentConfig:
    """Tests for flat vs keyed agent_config resolution."""

    def test_none_config_returns_none(self) -> None:
        """No config returns None."""
        assert _resolve_eval_data_agent_config(None, "model_a") is None

    def test_empty_config_returns_none(self) -> None:
        """Empty dict returns None."""
        assert _resolve_eval_data_agent_config({}, "model_a") is None

    def test_flat_config_returned_as_is(self) -> None:
        """Flat config applies to all agents."""
        config = {"timeout": 1200, "num_retries": 5}
        result = _resolve_eval_data_agent_config(config, "model_a")
        assert result == {"timeout": 1200, "num_retries": 5}

    def test_flat_config_with_no_agent_name(self) -> None:
        """Flat config with no agent name still returned."""
        config = {"timeout": 1200}
        result = _resolve_eval_data_agent_config(config, None)
        assert result == {"timeout": 1200}

    def test_keyed_config_matching_agent(self) -> None:
        """Keyed config returns matching agent's config."""
        config = {
            "model_a": {"timeout": 300},
            "model_b": {"timeout": 600},
        }
        result = _resolve_eval_data_agent_config(config, "model_a")
        assert result == {"timeout": 300}

    def test_keyed_config_no_match_returns_none(self) -> None:
        """Keyed config with unmatched agent returns None."""
        config = {
            "model_a": {"timeout": 300},
            "model_b": {"timeout": 600},
        }
        result = _resolve_eval_data_agent_config(config, "model_c")
        assert result is None

    def test_keyed_config_no_agent_name_returns_none(self) -> None:
        """Keyed config with no agent name returns None."""
        config = {
            "model_a": {"timeout": 300},
        }
        result = _resolve_eval_data_agent_config(config, None)
        assert result is None

    def test_keyed_config_with_null_entry_is_keyed(self) -> None:
        """Null entries mean "no override for that agent"; config stays keyed."""
        config = {"model_a": {"timeout": 300}, "model_b": None}
        result = _resolve_eval_data_agent_config(config, "model_a")
        assert result == {"timeout": 300}
        assert _resolve_eval_data_agent_config(config, "model_b") is None

    @pytest.mark.parametrize(
        "sibling",
        [
            {"provider": None},
            {"extra_request_params": {"auto_approve": False}},
        ],
    )
    @pytest.mark.parametrize("selected", [None, {"timeout": 300}])
    def test_keyed_siblings_do_not_change_format(
        self, sibling: dict[str, Any], selected: dict[str, Any] | None
    ) -> None:
        """Sibling agent names must not change the selected override's format."""
        config = {"chat": selected, **sibling}
        assert _resolve_eval_data_agent_config(config, "chat") == selected

    def test_flat_config_with_mapping_field_returned_as_is(self) -> None:
        """Flat config with a dict-valued field is flat, not keyed."""
        config = {
            "trace_source": "lf",
            "extra_request_params": {"no_tools": True},
        }
        result = _resolve_eval_data_agent_config(config, "model_a")
        assert result == config

    @pytest.mark.parametrize(
        "config",
        [
            {"auto_approve": None},
            {"trace_source": None},
            {"agent_ref": None},
            {"extra_request_params": {"no_tools": True}},
            {"mcp_headers": {"enabled": False}},
            {"mcp_headers": {"servers": "invalid"}},
        ],
    )
    def test_flat_nullable_and_mapping_fields(self, config: dict[str, Any]) -> None:
        """Keep supported null and mapping shapes flat, deferring content validation."""
        assert _resolve_eval_data_agent_config(config, "model_a") == config

    @pytest.mark.parametrize("agent_name", ["timeout", "auto_approve", "provider"])
    def test_keyed_override_for_scalar_field_agent_name(self, agent_name: str) -> None:
        """A dictionary under a scalar field name remains an agent override."""
        agents = AgentsConfig(
            agents={agent_name: HttpApiAgentConfig(auto_approve=True)}
        )
        config = {agent_name: {"auto_approve": False}}
        override = _resolve_eval_data_agent_config(config, agent_name)
        assert override == {"auto_approve": False}
        _, effective = agents.resolve_agent_config(agent_name, override)
        assert HttpApiAgentConfig.model_validate(effective).auto_approve is False
        assert _resolve_eval_data_agent_config(config, "other") is None

    @pytest.mark.parametrize(
        "agent_name,value",
        [
            ("extra_request_params", {"auto_approve": False}),
            ("mcp_headers", {"auto_approve": False}),
            ("auto_approve", None),
            ("trace_source", None),
        ],
    )
    def test_ambiguous_field_and_agent_name_rejected(
        self, agent_name: str, value: Any
    ) -> None:
        """Never silently choose a policy when flat and keyed shapes both fit."""
        with pytest.raises(ConfigurationError, match="Ambiguous agent_config"):
            _resolve_eval_data_agent_config({agent_name: value}, agent_name)

    def test_scalar_field_disambiguates_flat_mapping(self) -> None:
        """A scalar sibling makes the mapping unambiguously flat."""
        config = {"extra_request_params": {"no_tools": True}, "timeout": 300}
        assert _resolve_eval_data_agent_config(config, "extra_request_params") == config

    def test_keyed_null_for_non_nullable_field_agent_name(self) -> None:
        """A null entry for an agent named timeout still means no override."""
        assert _resolve_eval_data_agent_config({"timeout": None}, "timeout") is None

    @pytest.mark.parametrize("agent_name", [None, "model_a"])
    @pytest.mark.parametrize("auto_approve", [None, False, True])
    def test_flat_approval_override_reaches_effective_config(
        self, agent_name: str | None, auto_approve: bool | None
    ) -> None:
        """An explicit null or false must override an agent that approves tools."""
        agents = AgentsConfig(
            default=AgentDefaultConfig(agent=["model_a"]),
            agents={"model_a": HttpApiAgentConfig(auto_approve=True)},
        )
        override = _resolve_eval_data_agent_config(
            {"auto_approve": auto_approve}, agent_name
        )
        _, effective = agents.resolve_agent_config(agent_name, override)
        assert HttpApiAgentConfig.model_validate(effective).auto_approve is auto_approve
        assert agents.agents["model_a"].auto_approve is True

    @pytest.mark.parametrize(
        "config,expected",
        [
            ({"model_a": None}, True),
            ({"model_a": {"auto_approve": None}}, None),
        ],
    )
    def test_keyed_null_approval_semantics(
        self, config: dict[str, Any], expected: bool | None
    ) -> None:
        """A null agent entry inherits policy; a nested null field overrides it."""
        agents = AgentsConfig(agents={"model_a": HttpApiAgentConfig(auto_approve=True)})
        override = _resolve_eval_data_agent_config(config, "model_a")
        _, effective = agents.resolve_agent_config("model_a", override)
        assert HttpApiAgentConfig.model_validate(effective).auto_approve is expected

    @pytest.mark.parametrize("keyed", [False, True])
    def test_openshift_null_approval_is_rejected(self, keyed: bool) -> None:
        """Reject flat and keyed null approval overrides before OpenShift I/O."""
        agents = AgentsConfig(
            agents={"cluster": OpenshiftAgenticRunAgentConfig(namespace="test")}
        )
        config: dict[str, Any] = (
            {"cluster": {"auto_approve": None}} if keyed else {"auto_approve": None}
        )
        override = _resolve_eval_data_agent_config(config, "cluster")
        _, effective = agents.resolve_agent_config("cluster", override)
        with pytest.raises(
            ConfigurationError, match="auto_approve must be true or false"
        ):
            OpenshiftAgenticRunDriver(effective, enabled=False)
        assert agents.agents["cluster"].auto_approve is True

    @pytest.mark.parametrize("auto_approve", [False, True])
    def test_openshift_boolean_approval_override(self, auto_approve: bool) -> None:
        """Keep both boolean approval modes valid for OpenShift agents."""
        agents = AgentsConfig(
            agents={"cluster": OpenshiftAgenticRunAgentConfig(namespace="test")}
        )
        override = _resolve_eval_data_agent_config(
            {"auto_approve": auto_approve}, "cluster"
        )
        _, effective = agents.resolve_agent_config("cluster", override)
        parsed = OpenshiftAgenticRunAgentConfig.model_validate(effective)
        assert parsed.auto_approve is auto_approve
