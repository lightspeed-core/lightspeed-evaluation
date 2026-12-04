"""Ragas LLM Manager - Ragas-specific LLM wrapper using llm_factory."""

import logging
from json import JSONDecodeError
from typing import Any

import litellm
from pydantic import ValidationError
from ragas.llms import llm_factory
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt

from lightspeed_evaluation.core.llm.litellm_patch import setup_litellm_ssl
from lightspeed_evaluation.core.llm.manager import LLMManager
from lightspeed_evaluation.core.llm.retry import llm_retry

logger = logging.getLogger(__name__)


class _PerCallAsyncRetrying(AsyncRetrying):
    """AsyncRetrying that iterates a fresh copy for every request.

    Tenacity controllers are stateful; iterating one shared instance
    from concurrent requests corrupts the retry state. Instructor
    iterates the object passed as max_retries, so each iteration
    receives its own copy of the configuration.
    """

    def __aiter__(self) -> Any:  # type: ignore[override]
        """Yield a fresh controller copy for this iteration.

        The parent's ``__aiter__`` must be invoked on the copy — calling
        ``copy().__aiter__()`` would dispatch back into this override
        and recurse.
        """
        return AsyncRetrying.__aiter__(self.copy())


class RagasLLMManager:
    """Ragas LLM Manager - Creates LLM for Ragas 0.4+ metrics using llm_factory.

    This manager uses ragas's llm_factory with litellm provider to create an
    InstructorLLM that is compatible with ragas 0.4+ collections-based metrics.

    IMPORTANT: Ragas 0.4+ metrics internally use async operations even when
    calling sync methods like score(). We must use litellm.acompletion (async)
    instead of litellm.completion (sync) to avoid the error:
    "Cannot use agenerate() with a synchronous client"

    NOTE: Async logging is disabled in litellm_patch.py to prevent event loop
    conflicts when ragas creates new event loops via asyncio.run().
    """

    def __init__(self, llm_manager: LLMManager):
        """Initialize with LLM parameters from LLMManager.

        Args:
            llm_manager: Pre-configured LLMManager with validated parameters
        """
        self.model_name = llm_manager.get_model_name()
        self.llm_params = llm_manager.get_llm_params()

        # Always drop unsupported parameters for cross-provider compatibility
        litellm.drop_params = True

        # Setup SSL verification for litellm
        setup_litellm_ssl(self.llm_params)

        # Build inference kwargs from parameters
        # Rename max_completion_tokens to max_tokens for ragas/instructor compatibility
        # (OpenAI rejects requests with both set simultaneously)
        # Note: Forbidden keys are rejected at LLMParametersConfig load time
        inference_kwargs = dict(self.llm_params.get("parameters", {}))
        if "max_completion_tokens" in inference_kwargs:
            inference_kwargs["max_tokens"] = inference_kwargs.pop(
                "max_completion_tokens"
            )

        # Create LLM using ragas llm_factory with litellm provider
        # MUST use acompletion (async) because ragas 0.4 metrics use async internally.
        #
        # Retry semantics: the LLM retry policy (core/llm/retry.py — see its
        # docstring for why it owns the attempt budget) wraps acompletion,
        # whose litellm retry layers are zeroed per call. Ragas-specific
        # wrinkle: llm_factory patches the client with Instructor, whose
        # retry loop consumes the max_retries kwarg and would multiply the
        # transport retry budget. Instructor is therefore given a
        # validation-only retry: structured-output failures (malformed or
        # schema-invalid judge JSON) are re-asked up to num_retries + 1
        # times, while transport errors re-raise immediately so the LLM
        # retry policy owns them and the original provider error surfaces
        # (an integer max_retries would instead wrap exhaustions in
        # InstructorRetryException). Tenacity controllers are stateful and
        # Instructor iterates this one object for every request, so each
        # iteration gets a fresh copy — a shared controller corrupts its
        # state under concurrent requests.
        num_retries = self.llm_params["num_retries"]
        acompletion_with_retries = llm_retry(num_retries)(litellm.acompletion)

        async def retry_configured_acompletion(**kwargs: Any) -> Any:
            return await acompletion_with_retries(
                num_retries=0, max_retries=0, **kwargs
            )

        self.llm = llm_factory(
            provider="litellm",
            client=retry_configured_acompletion,
            model=self.model_name,
            timeout=self.llm_params.get("timeout"),
            max_retries=_PerCallAsyncRetrying(
                stop=stop_after_attempt(max(1, num_retries + 1)),
                retry=retry_if_exception_type((ValidationError, JSONDecodeError)),
                reraise=True,
            ),
            **inference_kwargs,
        )

        logger.info("Ragas LLM Manager configured with model: %s", self.model_name)

    def get_llm(self) -> Any:
        """Get the configured Ragas LLM (InstructorLLM).

        Returns:
            The InstructorLLM instance created by llm_factory
        """
        return self.llm

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the configured model."""
        params = self.llm_params.get("parameters", {})
        info: dict[str, Any] = {"model_name": self.model_name}
        # Only include temperature if explicitly set (not removed via null)
        if "temperature" in params:
            info["temperature"] = params["temperature"]
        return info
