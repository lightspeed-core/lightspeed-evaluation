"""Ragas LLM Manager - Ragas-specific LLM wrapper using llm_factory."""

import logging
from typing import Any

import litellm
from ragas.llms import llm_factory
from tenacity import AsyncRetrying, stop_after_attempt

from lightspeed_evaluation.core.llm.litellm_patch import setup_litellm_ssl
from lightspeed_evaluation.core.llm.manager import LLMManager
from lightspeed_evaluation.core.retry import llm_policy

logger = logging.getLogger(__name__)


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
        # Retry semantics: the shared retry engine (core/retry.py — see its
        # docstring for why it owns the attempt budget) wraps acompletion,
        # whose litellm retry layers are zeroed per call. Ragas-specific
        # wrinkle: llm_factory patches the client with Instructor, whose
        # retry layer consumes the max_retries kwarg. A single-attempt
        # AsyncRetrying with reraise=True disables Instructor's retries
        # AND preserves the original provider error (an integer
        # max_retries would wrap exhaustions in InstructorRetryException).
        policy = llm_policy(self.llm_params["num_retries"])
        acompletion_with_retries = policy.wrap(litellm.acompletion)

        async def retry_configured_acompletion(**kwargs: Any) -> Any:
            return await acompletion_with_retries(
                num_retries=0, max_retries=0, **kwargs
            )

        self.llm = llm_factory(
            provider="litellm",
            client=retry_configured_acompletion,
            model=self.model_name,
            timeout=self.llm_params.get("timeout"),
            max_retries=AsyncRetrying(stop=stop_after_attempt(1), reraise=True),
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
