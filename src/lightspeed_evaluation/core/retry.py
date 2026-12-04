"""Shared retry engine for all outbound-call retry policies.

Every retry in the codebase is expressed as a :class:`RetryPolicy`:
how many retries to attempt after the first try, which exceptions are
transient (worth retrying), how long to back off between attempts, and
what error surfaces when the budget is exhausted. The engine builds the
underlying tenacity decorator once; consumers only declare policy.

A preset ships with the engine:

- :func:`llm_policy` — LLM calls made through the framework's LLM
  interface (the metric stacks: custom, DeepEval, Ragas). These calls are
  idempotent, so server errors are retried; the provider's own error is
  reraised on exhaustion.

Contract (uniform across consumers): ``num_retries: N`` means exactly N
retries after the first attempt — N + 1 attempts in total for a
persistently failing transient error. ``num_retries: 0`` makes exactly
one attempt. Non-transient errors fail on the first attempt.

Why the engine owns the budget for LLM calls (and litellm's own retry
parameters are not used): litellm applies its retry parameters
inconsistently per provider transport. The OpenAI client honors
``max_retries`` (N + 1 attempts) but turns ``num_retries`` into 2N + 1;
the Gemini transport honors ``num_retries`` and ignores ``max_retries``
entirely. No single litellm parameter gives a portable attempt count, so
the LLM stacks zero litellm's layers — both ``num_retries`` and
``max_retries``, because different transports read different ones — and
apply this engine's policy at their call boundaries instead.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import update_wrapper
from typing import Any

from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from tenacity import (
    RetryError,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

# Transient LLM failures, normalized by litellm across providers.
# litellm maps most 5xx responses to these types, but some (e.g. 502)
# become other APIStatusError subclasses that retain the HTTP status
# code; the status-code check in _is_transient_llm_error covers those.
TRANSIENT_LLM_ERRORS: tuple[type[Exception], ...] = (
    RateLimitError,
    APIConnectionError,
    Timeout,
    ServiceUnavailableError,
    InternalServerError,
    BadGatewayError,
    ConnectionError,
    TimeoutError,
)

IsRetryable = Callable[[BaseException], bool]


def _is_transient_llm_error(exception: BaseException) -> bool:
    """Classify LLM exceptions as transient (safe to retry).

    Server-side HTTP failures (5xx) are transient regardless of which
    litellm exception type litellm mapped them to; client errors (4xx)
    never are.
    """
    if isinstance(exception, TRANSIENT_LLM_ERRORS):
        return True
    status_code = getattr(exception, "status_code", None)
    return isinstance(status_code, int) and 500 <= status_code <= 599


@dataclass(frozen=True)
class RetryPolicy:
    """Declarative retry policy applied by the shared engine.

    Attributes:
        num_retries: Retries after the first attempt (N + 1 total).
        is_retryable: Predicate classifying an exception as transient.
        wait_min: Minimum backoff between attempts, in seconds.
        wait_max: Maximum backoff between attempts, in seconds.
        exhaustion_error: Exception type raised when the budget is
            exhausted. ``None`` reraises the last original error.
        exhaustion_message: Message for ``exhaustion_error``; required
            when ``exhaustion_error`` is set.
    """

    num_retries: int
    is_retryable: IsRetryable
    wait_min: float = 1.0
    wait_max: float = 10.0
    exhaustion_error: type[Exception] | None = None
    exhaustion_message: str | None = None

    def __post_init__(self) -> None:
        """Validate that exhaustion errors carry a message."""
        if self.exhaustion_error is not None and not self.exhaustion_message:
            raise ValueError(
                "exhaustion_message is required when exhaustion_error is set"
            )

    @property
    def _attempts(self) -> int:
        return max(1, self.num_retries + 1)

    def _tenacity_decorator(self) -> Any:
        return retry(
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential(multiplier=1, min=self.wait_min, max=self.wait_max),
            retry=retry_if_exception(self.is_retryable),
            # The engine converts RetryError itself when an exhaustion
            # error is configured; otherwise the original error reraises.
            reraise=self.exhaustion_error is None,
        )

    def wrap(self, fn: Callable) -> Callable:
        """Wrap a sync or async callable with this retry policy.

        Tenacity handles coroutine functions natively, so the same
        wrapper applies to both calling conventions.
        """
        tenacity_wrapped = self._tenacity_decorator()(fn)

        if self.exhaustion_error is None:
            return tenacity_wrapped

        exhaustion_error = self.exhaustion_error
        exhaustion_message = self.exhaustion_message
        if exhaustion_error is None or exhaustion_message is None:
            raise ValueError(
                "exhaustion_error and exhaustion_message are required "
                "when exhaustion_error is configured"
            )

        if _is_coroutine(fn):

            async def exhausted_async(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await tenacity_wrapped(*args, **kwargs)
                except RetryError as error:
                    raise exhaustion_error(exhaustion_message) from error

            return update_wrapper(exhausted_async, fn)

        def exhausted(*args: Any, **kwargs: Any) -> Any:
            try:
                return tenacity_wrapped(*args, **kwargs)
            except RetryError as error:
                raise exhaustion_error(exhaustion_message) from error

        return update_wrapper(exhausted, fn)


def _is_coroutine(fn: Callable) -> bool:
    return inspect.iscoroutinefunction(fn)


def llm_policy(num_retries: int) -> RetryPolicy:
    """Retry policy for the framework's LLM interface.

    LLM calls through this interface are idempotent, so rate limits,
    timeouts, connection failures, and server errors (including 500) are
    retried. The provider's own error surfaces on exhaustion.
    """
    return RetryPolicy(
        num_retries=num_retries,
        is_retryable=_is_transient_llm_error,
        wait_min=1.0,
        wait_max=10.0,
    )
