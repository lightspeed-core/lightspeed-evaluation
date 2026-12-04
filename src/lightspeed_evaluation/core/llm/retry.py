"""Retry policy for the framework's LLM interface.

litellm applies its retry parameters inconsistently per provider
transport: the OpenAI client honors ``max_retries`` (N + 1 attempts) but
turns ``num_retries`` into 2N + 1; the Gemini transport honors
``num_retries`` and ignores ``max_retries`` entirely. No litellm
parameter gives a portable attempt count, so the LLM stacks zero
litellm's retry layers (both ``num_retries`` and ``max_retries``, set to
0 — different transports read different ones) and apply the decorator
from this module at their call boundaries instead.

Contract: ``llm.num_retries = N`` means exactly N retries after the
first attempt — N + 1 attempts in total for a persistently failing
transient error; ``0`` makes a single attempt. Rate-limit errors (429)
are retried; other client errors (4xx) are never retried. The provider's
own error surfaces on exhaustion.
"""

from collections.abc import Callable

from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from tenacity import (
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


def _is_transient_llm_error(exception: BaseException) -> bool:
    """Classify LLM exceptions as transient (safe to retry).

    Server-side HTTP failures (5xx) and rate-limit errors (429) are
    transient regardless of which litellm exception type litellm mapped
    them to; other client errors (4xx) never are.
    """
    if isinstance(exception, TRANSIENT_LLM_ERRORS):
        return True
    status_code = getattr(exception, "status_code", None)
    return isinstance(status_code, int) and (
        status_code == 429 or 500 <= status_code <= 599
    )


def llm_retry(num_retries: int) -> Callable:
    """Tenacity decorator for LLM calls: exactly num_retries + 1 attempts.

    Retries transient failures (rate limits, timeouts, connection
    errors, 5xx server errors) with exponential backoff and reraises the
    provider's original error when the budget is exhausted. Works for
    sync and async callables (tenacity handles coroutine functions
    natively; callable instances with an async ``__call__`` are not
    supported, matching tenacity's own convention detection).

    Args:
        num_retries: Retries after the first attempt.

    Returns:
        A decorator applying the retry policy.
    """
    return retry(
        stop=stop_after_attempt(max(1, num_retries + 1)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception(_is_transient_llm_error),
        reraise=True,
    )
