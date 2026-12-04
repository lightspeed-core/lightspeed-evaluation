"""Tests for the LLM retry policy."""

import asyncio
from typing import Any, cast

import pytest
from deepeval.models import LiteLLMModel
from litellm.exceptions import (
    BadGatewayError,
    BadRequestError,
    RateLimitError,
)
from litellm.types.utils import Choices, Message
from litellm.types.utils import ModelResponse as _ModelResponse
from pydantic import BaseModel
from pytest_mock import MockerFixture
from tenacity import wait_none

from lightspeed_evaluation.core.llm.custom import BaseCustomLLM
from lightspeed_evaluation.core.llm.deepeval import DeepEvalLLMManager
from lightspeed_evaluation.core.llm.ragas import RagasLLMManager
from lightspeed_evaluation.core.llm.retry import llm_retry
from lightspeed_evaluation.core.system.exceptions import LLMError


def _rate_limit() -> RateLimitError:
    """Build a litellm RateLimitError."""
    return RateLimitError(message="limited", llm_provider="openai", model="gpt-4")


@pytest.fixture(autouse=True)
def _no_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable real backoff sleeps in these tests.

    The retry loop and attempt-count assertions run real; only the wait
    between attempts is removed so the module does not sleep for
    seconds per test.
    """
    monkeypatch.setattr(
        "lightspeed_evaluation.core.llm.retry.wait_exponential",
        lambda **kwargs: wait_none(),
    )


def test_persistent_failure_makes_num_retries_plus_one_attempts() -> None:
    """A persistent rate limit stops after num_retries + 1 attempts."""
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        raise _rate_limit()

    with pytest.raises(RateLimitError):
        llm_retry(3)(flaky)()
    assert calls["count"] == 4


def test_zero_retries_makes_single_attempt() -> None:
    """num_retries=0 allows exactly one attempt."""
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        raise _rate_limit()

    with pytest.raises(RateLimitError):
        llm_retry(0)(flaky)()
    assert calls["count"] == 1


def test_client_error_fails_on_first_attempt() -> None:
    """4xx-class errors are never retried."""
    calls = {"count": 0}

    def bad_request() -> str:
        calls["count"] += 1
        raise ValueError("400 bad request")

    with pytest.raises(ValueError):
        llm_retry(3)(bad_request)()
    assert calls["count"] == 1


def test_recovers_within_budget() -> None:
    """A transient error that clears succeeds within the budget."""
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise _rate_limit()
        return "recovered"

    assert llm_retry(3)(flaky)() == "recovered"
    assert calls["count"] == 3


def test_async_recovers_within_budget() -> None:
    """Async callables use the same budget."""
    calls = {"count": 0}

    async def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise _rate_limit()
        return "recovered"

    assert asyncio.run(llm_retry(3)(flaky)()) == "recovered"
    assert calls["count"] == 3


def test_async_persistent_failure_stops_at_budget() -> None:
    """Async persistent failures stop after num_retries + 1 attempts."""
    calls = {"count": 0}

    async def flaky() -> str:
        calls["count"] += 1
        raise _rate_limit()

    with pytest.raises(RateLimitError):
        asyncio.run(llm_retry(2)(flaky)())
    assert calls["count"] == 3


def test_bad_gateway_is_retried() -> None:
    """502 responses (mapped to BadGatewayError) retry to the budget."""
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 2:
            raise BadGatewayError(
                message="bad gateway", llm_provider="openai", model="gpt-4"
            )
        return "ok"

    assert llm_retry(1)(flaky)() == "ok"
    assert calls["count"] == 2


def test_5xx_status_code_is_retried() -> None:
    """5xx statuses retained on unmapped exception types are retried."""

    class ServerHiccup(Exception):
        """Stands in for an unmapped litellm 5xx mapping."""

        status_code = 503

    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 2:
            raise ServerHiccup()
        return "ok"

    assert llm_retry(1)(flaky)() == "ok"
    assert calls["count"] == 2


def test_429_status_code_is_retried() -> None:
    """A 429 status retained outside the litellm types is retried."""

    class Throttle(Exception):
        """Stands in for a 429 outside the litellm exception types."""

        status_code = 429

    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 2:
            raise Throttle()
        return "ok"

    assert llm_retry(1)(flaky)() == "ok"
    assert calls["count"] == 2


def test_4xx_status_code_is_not_retried() -> None:
    """4xx statuses never retry via the status-code check."""

    class ClientHiccup(Exception):
        """Stands in for a 4xx response with a retained status."""

        status_code = 404

    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        raise ClientHiccup()

    with pytest.raises(ClientHiccup):
        llm_retry(3)(flaky)()
    assert calls["count"] == 1


# --- Wiring: the metric stacks apply the policy at their boundaries ---
# The LLM call is faked at the litellm boundary (the external dependency);
# everything above it — manager construction, decorator application,
# tenacity's retry loop — runs real, so these tests pin the retry budget
# each stack delivers to litellm.


class AnswerSchema(BaseModel):
    """Response schema for schema-path tests."""

    answer: str


_PARAMS = {"num_retries": 3, "timeout": 5, "parameters": {}}


def _counting_completion(calls: list) -> Any:
    """Build a fake litellm.completion that records calls and rate-limits."""

    def fake_completion(**kwargs: Any) -> None:
        calls.append(kwargs)
        raise _rate_limit()

    return fake_completion


def _counting_acompletion(calls: list) -> Any:
    """Build a fake litellm.acompletion that records calls and rate-limits."""

    async def fake_acompletion(**kwargs: Any) -> None:
        calls.append(kwargs)
        raise _rate_limit()

    return fake_acompletion


def _assert_zeroed(call_kwargs: dict) -> None:
    """litellm's retry layers must be zeroed; the policy owns the budget."""
    assert call_kwargs.get("num_retries") == 0
    assert call_kwargs.get("max_retries") == 0


class _StubLLMManager:
    """Minimal stand-in for LLMManager (get_model_name/get_llm_params)."""

    def __init__(self, params: dict) -> None:
        self._params = params

    def get_model_name(self) -> str:
        """Return the stub model name."""
        return "openai/gpt-4o-mini"

    def get_llm_params(self) -> dict:
        """Return the stub LLM parameters."""
        return self._params


class TestCustomWiring:
    """BaseCustomLLM.call applies the retry budget to litellm.completion."""

    # pylint: disable=too-few-public-methods

    @pytest.mark.parametrize("num_retries,expected", [(0, 1), (3, 4)])
    def test_budget_through_custom_call(
        self, mocker: MockerFixture, num_retries: int, expected: int
    ) -> None:
        """Persistent rate limits make exactly num_retries + 1 calls."""
        calls: list = []
        mocker.patch(
            "lightspeed_evaluation.core.llm.custom.litellm.completion",
            new=_counting_completion(calls),
        )
        llm = BaseCustomLLM(
            "openai/gpt-4o-mini", {**_PARAMS, "num_retries": num_retries}
        )

        with pytest.raises(LLMError) as exc_info:
            llm.call("hi")

        assert len(calls) == expected
        _assert_zeroed(calls[0])
        # The caller-facing wrapper chains the original provider error.
        assert isinstance(exc_info.value.__cause__, RateLimitError)


class TestDeepEvalWiring:
    """DeepEvalLLMManager applies the retry budget to the model impls."""

    # pylint: disable=too-few-public-methods

    @pytest.mark.parametrize("num_retries,expected", [(0, 1), (3, 4)])
    def test_budget_through_deepeval_generate(
        self, mocker: MockerFixture, num_retries: int, expected: int
    ) -> None:
        """Persistent rate limits make exactly num_retries + 1 calls."""
        calls: list = []
        mocker.patch(
            "lightspeed_evaluation.core.llm.deepeval.litellm.completion",
            new=_counting_completion(calls),
        )
        manager = DeepEvalLLMManager(
            "openai/gpt-4o-mini", {**_PARAMS, "num_retries": num_retries}
        )

        with pytest.raises(RateLimitError):
            manager.llm_model.generate("hi")

        assert len(calls) == expected
        _assert_zeroed(calls[0])

    @pytest.mark.parametrize("num_retries,expected", [(0, 1), (3, 4)])
    def test_budget_through_deepeval_a_generate(
        self, mocker: MockerFixture, num_retries: int, expected: int
    ) -> None:
        """The async impl path uses the same budget."""
        calls: list = []
        mocker.patch(
            "lightspeed_evaluation.core.llm.deepeval.litellm.acompletion",
            new=_counting_acompletion(calls),
        )
        manager = DeepEvalLLMManager(
            "openai/gpt-4o-mini", {**_PARAMS, "num_retries": num_retries}
        )

        with pytest.raises(RateLimitError):
            asyncio.run(manager.llm_model.a_generate("hi"))

        assert len(calls) == expected

    @pytest.mark.skipif(
        not hasattr(LiteLLMModel, "_note_schema_rejection"),
        reason="DeepEval version does not implement the schema fallback",
    )
    def test_schema_fallback_adds_one_call_beyond_the_budget(
        self, mocker: MockerFixture
    ) -> None:
        """DeepEval retries once without response_format on schema rejection.

        When a provider rejects the response schema with a bad request,
        DeepEval's _generate falls back to a plain completion and parses
        the JSON itself. That fallback is a schema-compatibility retry,
        not a transient retry: it adds one provider call that is outside
        the num_retries budget (documented in the configuration guide).
        """
        counter = {"count": 0}

        def schema_rejecting_completion(**kwargs: Any) -> Any:
            counter["count"] += 1
            if kwargs.get("response_format") is not None:
                raise BadRequestError(
                    message="response_format is not supported with this "
                    "model version",
                    model="gpt-4o-mini",
                    llm_provider="openai",
                )
            return _plain_json_response()

        mocker.patch(
            "lightspeed_evaluation.core.llm.deepeval.litellm.completion",
            new=schema_rejecting_completion,
        )
        manager = DeepEvalLLMManager(
            "openai/gpt-4o-mini", {**_PARAMS, "num_retries": 0}
        )

        text, _cost = manager.llm_model.generate("hi", schema=cast(Any, AnswerSchema))

        # One schema attempt + one fallback attempt = 2 calls with
        # num_retries=0; the fallback is documented as an exception to
        # the single-attempt contract.
        assert counter["count"] == 2
        assert isinstance(text, AnswerSchema)
        assert text.answer == "ok"


class TestRagasWiring:
    """RagasLLMManager applies the retry budget to acompletion."""

    # pylint: disable=too-few-public-methods

    @pytest.mark.parametrize("num_retries,expected", [(0, 1), (3, 4)])
    def test_budget_through_ragas_agenerate(
        self, mocker: MockerFixture, num_retries: int, expected: int
    ) -> None:
        """Persistent rate limits make exactly num_retries + 1 calls."""
        calls: list = []
        mocker.patch(
            "lightspeed_evaluation.core.llm.ragas.litellm.acompletion",
            new=_counting_acompletion(calls),
        )
        manager = RagasLLMManager(
            cast(Any, _StubLLMManager({**_PARAMS, "num_retries": num_retries}))
        )

        with pytest.raises(RateLimitError):
            asyncio.run(manager.llm.agenerate("hi", AnswerSchema))

        assert len(calls) == expected
        _assert_zeroed(calls[0])

    def test_ragas_recovers_from_malformed_judge_output(
        self, mocker: MockerFixture
    ) -> None:
        """Structured-output failures are re-asked by Instructor.

        Instructor's retry loop is configured to retry only validation
        failures (malformed or schema-invalid judge JSON); transport
        errors pass through to the LLM retry policy. A judge returning
        invalid JSON once must recover on the next attempt.
        """
        calls: list = []

        async def sometimes_malformed(**kwargs: Any) -> Any:
            calls.append(kwargs)
            if len(calls) == 1:
                return _plain_invalid_response()
            return _plain_json_response()

        mocker.patch(
            "lightspeed_evaluation.core.llm.ragas.litellm.acompletion",
            new=sometimes_malformed,
        )
        manager = RagasLLMManager(
            cast(Any, _StubLLMManager({**_PARAMS, "num_retries": 3}))
        )

        result = asyncio.run(manager.llm.agenerate("hi", AnswerSchema))

        assert result.answer == "ok"
        assert len(calls) == 2


def _plain_invalid_response() -> Any:
    """Build a chat completion returning non-JSON content."""
    return _ModelResponse(
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content="not json", role="assistant"),
            )
        ],
        model="gpt-4o-mini",
    )


def _plain_json_response() -> Any:
    """Build a minimal chat completion returning schema-parseable JSON."""
    return _ModelResponse(
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content='{"answer": "ok"}', role="assistant"),
            )
        ],
        model="gpt-4o-mini",
    )
