# pylint: disable=redefined-outer-name,too-few-public-methods

"""Unit tests for the uaem_client metric framework (prompt-only).

Skipped unless the ``uaem-client-side-poc`` extra is installed, since the framework
depends on the metric library it ships.
"""

from typing import Any, Optional, cast

import pytest
from pytest_mock import MockerFixture

pytest.importorskip("client_side", reason="requires the uaem-client-side-poc extra")

# pylint: disable=wrong-import-position
from lightspeed_evaluation.core.metrics.uaem import (
    UAEMClientMetrics,
    build_traces,
    call_judge,
    format_pass_condition,
)
from lightspeed_evaluation.core.metrics.uaem import (
    metrics as metrics_module,
)
from lightspeed_evaluation.core.models import (
    EvaluationData,
    EvaluationScope,
    TurnData,
)

UAEM_METRIC_NAMES = [
    "req_coverage_prop_model",
    "scope_containment_prop_model",
    "granularity_fit_score_model",
]


class StubLLM:
    """Stands in for BaseCustomLLM, replying based on the prompt it is given."""

    def __init__(self, *_: Any, **__: Any) -> None:
        """Record the model name and the calls made."""
        self.model_name = "openai/gpt-4o-mini"
        self.calls: list[tuple[str, Optional[str]]] = []

    def call(
        self,
        prompt: str,
        return_single: bool = True,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Return a canned structured reply for whichever judge prompt arrived."""
        del return_single, kwargs
        self.calls.append((prompt, system_prompt))
        if "requirements" in prompt:
            return '{"total_requirements": 4, "requirements_satisfied": 3}'
        if "deviate materially" in prompt:
            return '{"count": 1}'
        return '{"label": -1}'


@pytest.fixture
def llm_manager(mocker: MockerFixture) -> Any:
    """Minimal stand-in for LLMManager."""
    manager = mocker.MagicMock()
    manager.get_model_name.return_value = "openai/gpt-4o-mini"
    manager.get_llm_params.return_value = {}
    return manager


@pytest.fixture
def stub_llm(monkeypatch: pytest.MonkeyPatch) -> StubLLM:
    """Replace BaseCustomLLM wherever the handler constructs one."""
    instance = StubLLM()
    monkeypatch.setattr(metrics_module, "BaseCustomLLM", lambda *a, **k: instance)
    return instance


@pytest.fixture
def conv_data() -> EvaluationData:
    """Two-turn conversation covering both evaluation scopes."""
    return EvaluationData(
        conversation_group_id="conv1",
        turns=[
            TurnData(
                turn_id="t1",
                query="Explain A and B.",
                response="A is this. B is unrelated trivia. A matters. B is odd.",
            ),
            TurnData(turn_id="t2", query="And C?", response="C is that."),
        ],
    )


def turn_scope(conv_data: EvaluationData, index: int = 0) -> EvaluationScope:
    """Scope for a single turn."""
    return EvaluationScope(turn_idx=index, turn_data=conv_data.turns[index])


def conversation_scope() -> EvaluationScope:
    """Scope for the whole conversation."""
    return EvaluationScope(is_conversation=True)


class TestTraceMapping:
    """Tests for build_traces."""

    def test_turn_level_yields_one_trace(self, conv_data: EvaluationData) -> None:
        """Turn-level evaluation maps the turn to a single trace."""
        traces = build_traces(conv_data, turn_scope(conv_data))

        assert len(traces) == 1
        assert traces[0]["input"] == "Explain A and B."

    def test_conversation_level_yields_one_trace_per_turn(
        self, conv_data: EvaluationData
    ) -> None:
        """Conversation-level evaluation maps every usable turn."""
        assert len(build_traces(conv_data, conversation_scope())) == 2

    def test_turns_without_a_response_are_skipped(self) -> None:
        """A turn with no response cannot be scored and is dropped."""
        data = EvaluationData(
            conversation_group_id="c",
            turns=[
                TurnData(turn_id="t1", query="q"),
                TurnData(turn_id="t2", query="q2", response="r"),
            ],
        )

        assert len(build_traces(data, conversation_scope())) == 1


class TestPassConditionRendering:
    """Tests for format_pass_condition."""

    def test_a_threshold_rule_renders_with_its_operand(self) -> None:
        """The native rule is text because TracePassCondition has no str form."""
        from client_side import get_spec  # pylint: disable=import-outside-toplevel

        condition = get_spec(
            "req_coverage_prop_model"
        ).metadata.default_trace_pass_condition
        assert format_pass_condition(condition) == "gte(0.9)"

    def test_a_range_rule_renders_both_bounds(self) -> None:
        """Granularity passes only at exactly 0, on its own [-1, 1] scale."""
        from client_side import get_spec  # pylint: disable=import-outside-toplevel

        condition = get_spec(
            "granularity_fit_score_model"
        ).metadata.default_trace_pass_condition
        assert format_pass_condition(condition) == "between(0.0, 0.0)"

    def test_no_condition_renders_as_nothing(self) -> None:
        """A metric need not declare one."""
        assert format_pass_condition(None) is None


class TestStructuredOutputRetry:
    """Tests for call_judge."""

    def test_retries_once_on_an_unparsable_reply(self) -> None:
        """A judge that wraps JSON in prose gets one corrective retry."""
        from client_side import get_spec  # pylint: disable=import-outside-toplevel

        spec = get_spec("granularity_fit_score_model")

        class FlakyLLM:
            """Replies with prose first, then valid JSON."""

            def __init__(self) -> None:
                self.calls = 0

            def call(
                self,
                prompt: str,
                return_single: bool = True,
                system_prompt: Optional[str] = None,
                **kwargs: Any,
            ) -> str:
                """Return prose on the first call and JSON on the second."""
                del prompt, return_single, system_prompt, kwargs
                self.calls += 1
                return "sure thing!" if self.calls == 1 else '{"label": 1}'

        llm = FlakyLLM()
        parsed = call_judge(
            cast(Any, llm),
            system_prompt="s",
            user_prompt="u",
            output_model=spec.output_model,
            parse=spec.parse,
        )

        assert parsed.label == 1
        assert llm.calls == 2

    def test_the_parse_belongs_to_the_library(self) -> None:
        """The spec's parser is used, fences and all — we do not re-derive it."""
        from client_side import get_spec  # pylint: disable=import-outside-toplevel

        spec = get_spec("granularity_fit_score_model")

        class FencedLLM:
            """Wraps its JSON in a markdown fence, as judges often do."""

            def call(self, *_: Any, **__: Any) -> str:
                """Return fenced JSON."""
                return '```json\n{"label": 0}\n```'

        parsed = call_judge(
            cast(Any, FencedLLM()),
            system_prompt="s",
            user_prompt="u",
            output_model=spec.output_model,
            parse=spec.parse,
        )

        assert parsed.label == 0


class TestHandler:
    """Tests for the uaem_client handler."""

    @pytest.mark.usefixtures("stub_llm")
    @pytest.mark.parametrize("metric_name", UAEM_METRIC_NAMES)
    def test_every_metric_scores_within_the_contract(
        self,
        metric_name: str,
        conv_data: EvaluationData,
        llm_manager: Any,
    ) -> None:
        """Every metric reports a score inside [0, 1]."""
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate(metric_name, conv_data, turn_scope(conv_data))

        assert scored.score is not None
        assert 0.0 <= scored.score <= 1.0
        assert metric_name in scored.reason

    @pytest.mark.usefixtures("stub_llm")
    @pytest.mark.parametrize("metric_name", UAEM_METRIC_NAMES)
    def test_every_metric_carries_its_native_scale_in_band(
        self,
        metric_name: str,
        conv_data: EvaluationData,
        llm_manager: Any,
    ) -> None:
        """The rollup's input arrives on the result, not through a file.

        This is the whole point of the handover: the native score, the
        scale it lives on and the metric's own pass rule all reach
        finalization on the object the handler returns.
        """
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate(metric_name, conv_data, turn_scope(conv_data))

        assert scored.raw_score is not None
        assert scored.score_min is not None and scored.score_max is not None
        assert scored.pass_condition

    @pytest.mark.usefixtures("stub_llm")
    def test_the_native_score_is_not_the_reported_one(
        self, conv_data: EvaluationData, llm_manager: Any
    ) -> None:
        """The rollup needs -1.0, not the 0.0 that gets reported.

        Feeding the reported score to the rollup applies the indicator's
        ``1 - |x|`` a second time and silently inverts the verdict.
        """
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate(
            "granularity_fit_score_model", conv_data, turn_scope(conv_data)
        )

        assert scored.raw_score == pytest.approx(-1.0)
        assert scored.score == pytest.approx(0.0)
        assert (scored.score_min, scored.score_max) == (-1.0, 1.0)
        assert scored.pass_condition == "between(0.0, 0.0)"

    @pytest.mark.usefixtures("stub_llm")
    def test_a_zero_to_one_metric_reports_its_native_score_unchanged(
        self, conv_data: EvaluationData, llm_manager: Any
    ) -> None:
        """Only a metric off [0, 1] is transformed; the rest pass through."""
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate(
            "req_coverage_prop_model", conv_data, turn_scope(conv_data)
        )

        assert scored.raw_score == pytest.approx(0.75)
        assert scored.score == pytest.approx(0.75)

    @pytest.mark.usefixtures("stub_llm")
    def test_unknown_metrics_are_rejected(
        self, conv_data: EvaluationData, llm_manager: Any
    ) -> None:
        """An unsupported metric name returns a null score and a reason."""
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate("nope", conv_data, turn_scope(conv_data))

        assert scored.score is None
        assert "Unsupported" in scored.reason

    @pytest.mark.usefixtures("stub_llm")
    def test_a_turn_with_nothing_to_score_is_not_a_failure(
        self, llm_manager: Any
    ) -> None:
        """No query/response pair means no score, and no exception."""
        handler = UAEMClientMetrics(llm_manager)
        data = EvaluationData(
            conversation_group_id="c", turns=[TurnData(turn_id="t1", query="q")]
        )

        scored = handler.evaluate("req_coverage_prop_model", data, turn_scope(data))

        assert scored.score is None and scored.raw_score is None
        assert "No usable query/response pairs" in scored.reason

    def test_system_prompt_is_sent_as_a_system_message(
        self, conv_data: EvaluationData, stub_llm: StubLLM, llm_manager: Any
    ) -> None:
        """The judge persona is a system message, not a prompt prefix."""
        handler = UAEMClientMetrics(llm_manager)

        handler.evaluate(
            "granularity_fit_score_model", conv_data, turn_scope(conv_data)
        )

        _, system_prompt = stub_llm.calls[-1]
        assert system_prompt is not None
        assert "evaluation judge" in system_prompt

    def test_conversation_level_scores_every_usable_turn(
        self, conv_data: EvaluationData, stub_llm: StubLLM, llm_manager: Any
    ) -> None:
        """Conversation scope judges each turn and averages across them."""
        handler = UAEMClientMetrics(llm_manager)

        scored = handler.evaluate(
            "req_coverage_prop_model", conv_data, conversation_scope()
        )

        assert scored.score == pytest.approx(0.75)
        assert len(stub_llm.calls) == 2

    @pytest.mark.usefixtures("stub_llm")
    def test_the_handler_holds_no_state_between_judges(
        self, conv_data: EvaluationData, llm_manager: Any
    ) -> None:
        """A judge panel needs one handler per judge and nothing more.

        Approach A's handler is a closure over a client and a lookup; there
        is no per-run accumulator to reset, which is what makes the panel
        case free.
        """
        first = UAEMClientMetrics(llm_manager)
        second = UAEMClientMetrics(llm_manager)

        a = first.evaluate("req_coverage_prop_model", conv_data, turn_scope(conv_data))
        b = second.evaluate("req_coverage_prop_model", conv_data, turn_scope(conv_data))

        assert a == b
