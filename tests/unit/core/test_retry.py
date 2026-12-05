"""Tests for the shared retry engine."""

import asyncio

import pytest
from litellm.exceptions import BadGatewayError, RateLimitError

from lightspeed_evaluation.core.retry import RetryPolicy, llm_policy


class _ServerError(Exception):
    """Stands in for a retryable server error."""


class _AuthError(Exception):
    """Stands in for a non-retryable client error."""


def _rate_limit(message: str = "limited") -> RateLimitError:
    """Build a litellm RateLimitError for retry classification tests."""
    return RateLimitError(message=message, llm_provider="openai", model="gpt-4")


class TestRetryPolicyAttempts:
    """num_retries N means exactly N + 1 attempts on persistent failure."""

    def test_persistent_failure_makes_num_retries_plus_one_attempts(self) -> None:
        """A persistent retryable error stops after num_retries + 1 attempts."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            raise _ServerError("down")

        policy = RetryPolicy(
            num_retries=3, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        with pytest.raises(_ServerError):
            policy.wrap(flaky)()
        assert calls["count"] == 4

    def test_zero_retries_makes_single_attempt(self) -> None:
        """num_retries=0 allows exactly one attempt."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            raise _ServerError("down")

        policy = RetryPolicy(
            num_retries=0, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        with pytest.raises(_ServerError):
            policy.wrap(flaky)()
        assert calls["count"] == 1

    def test_non_retryable_error_fails_on_first_attempt(self) -> None:
        """Non-retryable errors are never retried."""
        calls = {"count": 0}

        def bad_request() -> str:
            calls["count"] += 1
            raise _AuthError("nope")

        policy = RetryPolicy(
            num_retries=3, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        with pytest.raises(_AuthError):
            policy.wrap(bad_request)()
        assert calls["count"] == 1

    def test_recovers_within_budget(self) -> None:
        """A transient error that clears succeeds within the budget."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            if calls["count"] < 3:
                raise _ServerError("down")
            return "recovered"

        policy = RetryPolicy(
            num_retries=3, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        assert policy.wrap(flaky)() == "recovered"
        assert calls["count"] == 3

    def test_async_recovers_within_budget(self) -> None:
        """Async callables recover within the same budget."""
        calls = {"count": 0}

        async def flaky() -> str:
            calls["count"] += 1
            if calls["count"] < 3:
                raise _ServerError("down")
            return "recovered"

        policy = RetryPolicy(
            num_retries=3, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        assert asyncio.run(policy.wrap(flaky)()) == "recovered"
        assert calls["count"] == 3

    def test_async_persistent_failure_makes_num_retries_plus_one_attempts(self) -> None:
        """Async persistent failures stop after num_retries + 1 attempts."""
        calls = {"count": 0}

        async def flaky() -> str:
            calls["count"] += 1
            raise _ServerError("down")

        policy = RetryPolicy(
            num_retries=2, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        with pytest.raises(_ServerError):
            asyncio.run(policy.wrap(flaky)())
        assert calls["count"] == 3


class TestRetryPolicyExhaustion:
    """Exhaustion handling is part of the policy."""

    def test_exhaustion_error_wraps_retry_error(self) -> None:
        """Configured exhaustion errors replace tenacity's RetryError."""

        class Wrapped(Exception):
            """Exhaustion error type."""

        def flaky() -> str:
            raise _ServerError("down")

        policy = RetryPolicy(
            num_retries=1,
            is_retryable=lambda e: isinstance(e, _ServerError),
            wait_min=0.01,
            wait_max=0.01,
            exhaustion_error=Wrapped,
            exhaustion_message="budget spent",
        )
        with pytest.raises(Wrapped, match="budget spent"):
            policy.wrap(flaky)()

    def test_exhaustion_error_requires_message(self) -> None:
        """Exhaustion errors without a message are rejected."""
        with pytest.raises(ValueError, match="exhaustion_message"):
            RetryPolicy(
                num_retries=1,
                is_retryable=lambda e: isinstance(e, _ServerError),
                exhaustion_error=ValueError,
            )  # pylint: disable=no-value-for-parameter

    def test_reraise_surfaces_original_error_by_default(self) -> None:
        """Without an exhaustion error the original error reraises."""

        def flaky() -> str:
            raise _ServerError("original failure")

        policy = RetryPolicy(
            num_retries=1, is_retryable=lambda e: isinstance(e, _ServerError)
        )
        with pytest.raises(_ServerError, match="original failure"):
            policy.wrap(flaky)()


class TestLLMPolicy:
    """The LLM-interface preset classifies litellm transient errors."""

    def test_rate_limit_is_retryable(self) -> None:
        """litellm RateLimitError is classified transient."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            if calls["count"] < 2:
                raise _rate_limit()
            return "ok"

        assert llm_policy(1).wrap(flaky)() == "ok"
        assert calls["count"] == 2

    def test_persistent_rate_limit_stops_at_budget(self) -> None:
        """Persistent rate limits stop at the configured budget."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            raise _rate_limit()

        with pytest.raises(RateLimitError):
            llm_policy(1).wrap(flaky)()
        assert calls["count"] == 2

    def test_bad_gateway_error_is_retryable(self) -> None:
        """502 responses (mapped to BadGatewayError) are retried."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            if calls["count"] < 2:
                raise BadGatewayError(
                    message="bad gateway", llm_provider="openai", model="gpt-4"
                )
            return "ok"

        assert llm_policy(1).wrap(flaky)() == "ok"
        assert calls["count"] == 2

    def test_server_status_code_is_retryable(self) -> None:
        """5xx statuses retained on exception types are retried."""

        class ServerHiccup(Exception):
            """Stands in for an unmapped litellm 5xx mapping."""

            status_code = 503

        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            if calls["count"] < 2:
                raise ServerHiccup()
            return "ok"

        assert llm_policy(1).wrap(flaky)() == "ok"
        assert calls["count"] == 2

    def test_client_status_codes_are_not_retried(self) -> None:
        """4xx statuses are never retried via the status-code check."""

        class ClientHiccup(Exception):
            """Stands in for a 4xx response with a retained status."""

            status_code = 404

        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            raise ClientHiccup()

        with pytest.raises(ClientHiccup):
            llm_policy(3).wrap(flaky)()
        assert calls["count"] == 1

    def test_non_transient_error_not_retried(self) -> None:
        """Non-transient errors are not retried by the preset."""
        calls = {"count": 0}

        def flaky() -> str:
            calls["count"] += 1
            raise ValueError("bad request")

        with pytest.raises(ValueError):
            llm_policy(1).wrap(flaky)()
        assert calls["count"] == 1
