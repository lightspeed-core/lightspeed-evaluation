"""API client for actual data generation."""

import hashlib
import json
import logging
import os
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Optional, cast

import httpx
from diskcache import Cache
from tenacity import (
    RetryError,
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from lightspeed_evaluation.core.api.sca_parser import (
    SCAStreamResult,
    enrich_from_trace,
    has_kb_search,
    read_sca_stream,
    resolve_sca_contexts,
)
from lightspeed_evaluation.core.api.streaming_parser import (
    parse_responses_streaming,
    parse_streaming_response,
)
from lightspeed_evaluation.core.api.token_manager import TokenManager
from lightspeed_evaluation.core.constants import (
    SUPPORTED_ENDPOINT_TYPES,
)
from lightspeed_evaluation.core.models import APIConfig, APIRequest, APIResponse
from lightspeed_evaluation.core.models.agents import HttpApiAgentConfig
from lightspeed_evaluation.core.system.exceptions import APIError

logger = logging.getLogger(__name__)

# Trace observations are ingested asynchronously by the SCA backend, so they may
# not be queryable the moment the stream ends. Delays (seconds) between re-fetches
# when search_knowledge_base ran but the trace API returned nothing. About 30s in
# total: ~7s was not enough under concurrent load (12% of turns lost contexts).
SCA_TRACE_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 15.0)


class _ToolApprovalError(APIError):
    """An approval failed after the streaming conversation already started."""


def _is_connection_failure(exception: BaseException | None) -> bool:
    """Check if the exception happened before the request could be sent.

    Only connection-establishment failures are retried. Once a connection is
    established the server may already have processed the request, and the
    query endpoints have no idempotency contract, so replaying it could
    duplicate a conversation turn.

    Args:
        exception: The exception to check, typically an ``__cause__``.

    Returns:
        True if the exception is safe to retry.
    """
    return isinstance(exception, (httpx.ConnectError, httpx.ConnectTimeout))


def _is_retryable_server_error(exception: BaseException) -> bool:
    """Check if an exception is transient and the request should be retried.

    Connection failures, 429, and transient 5xx responses are retried. 500
    Internal Server Error is excluded as it may indicate a permanent server
    bug.

    Args:
        exception: The exception to check.

    Returns:
        True if the exception is transient and the request should be retried.
    """
    # Replaying a conversation after an approval failure could repeat mutations.
    if isinstance(exception, _ToolApprovalError):
        return False
    # Query methods wrap unexpected failures in APIError, so tenacity only
    # sees the wrapper; inspect the cause to keep the retry effective.
    if _is_connection_failure(exception):
        return True
    if isinstance(exception, APIError) and _is_connection_failure(exception.__cause__):
        return True
    if not isinstance(exception, httpx.HTTPStatusError):
        return False
    status = exception.response.status_code
    return status in (429, 502, 503, 504)


# pylint: disable-next=too-many-instance-attributes
class APIClient:
    """API client for actual data generation."""

    def __init__(
        self,
        config: APIConfig | HttpApiAgentConfig,
    ):
        """Initialize the client with configuration."""
        self.config = config

        self.client: Optional[httpx.Client] = None
        self._token_manager = (
            TokenManager.from_environment(
                token_url_env="SSO_TOKEN_URL",
                client_id_env="SSO_CLIENT_ID",
                refresh_token_env="SSO_REFRESH_TOKEN",
            )
            if config.endpoint_type == "sca_stream"
            else None
        )

        cache = None
        if config.cache_enabled:
            cache = Cache(config.cache_dir)
        self.cache = cache

        self._validate_endpoint_type()
        self._setup_client()

        # Wrap methods with retry decorator for handling 429 Too Many Requests errors
        retry_decorator = self._create_retry_decorator()
        self._standard_query_with_retry = retry_decorator(self._standard_query)
        self._streaming_query_with_retry = retry_decorator(self._streaming_query)
        self._rlsapi_infer_query_with_retry = retry_decorator(self._rlsapi_infer_query)
        self._responses_query_with_retry = retry_decorator(self._responses_query)
        self._sca_stream_query_with_retry = retry_decorator(self._sca_stream_query)

    def _create_retry_decorator(self) -> Any:
        return retry(
            retry=retry_if_exception(_is_retryable_server_error),
            stop=stop_after_attempt(
                self.config.num_retries + 1
            ),  # +1 to account for the initial attempt
            wait=wait_exponential(multiplier=1, min=4, max=60),  # multiplier * 2^x
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=False,  # If all retry attempts are exhausted, RetryError is raised
        )

    def _validate_endpoint_type(self) -> None:
        """Validate endpoint type is supported."""
        if self.config.endpoint_type not in SUPPORTED_ENDPOINT_TYPES:
            raise APIError(
                f"Unsupported endpoint type: {self.config.endpoint_type}. "
                f"Must be one of {SUPPORTED_ENDPOINT_TYPES}"
            )

    def _setup_client(self) -> None:
        """Initialize API client with authentication."""
        try:
            if self.config.ssl_verify:
                if self.config.ssl_cert_file:
                    verify: bool | str = os.path.expandvars(
                        os.path.expanduser(self.config.ssl_cert_file)
                    )
                else:
                    verify = True
            else:
                verify = False
            if (
                self.config.auto_approve
                and self.config.endpoint_type == "streaming"
                and not verify
            ):
                logger.warning(
                    "auto_approve is running with TLS verification disabled; "
                    "any party able to impersonate the OLS endpoint can "
                    "trigger tool approvals with this client's credentials"
                )
            self.client = httpx.Client(
                base_url=self.config.api_base,
                verify=verify,
                timeout=self.config.timeout,
                # A long-running query can outlive the server's keep-alive
                # timeout, leaving a socket the server has already closed. Open
                # a fresh connection per query instead of reusing it.
                limits=httpx.Limits(max_keepalive_connections=0),
            )
            self.client.headers.update({"Content-Type": "application/json"})

            # Set up MCP headers based on configuration
            mcp_headers_dict = self._build_mcp_headers()
            if mcp_headers_dict:
                self.client.headers.update(
                    {"MCP-HEADERS": json.dumps(mcp_headers_dict)}
                )
            elif self._token_manager is None:
                # Use API_KEY environment variable for authentication (backward compatibility)
                api_key = os.getenv("API_KEY")
                if api_key and self.client:
                    self.client.headers.update({"Authorization": f"Bearer {api_key}"})

        except Exception as e:
            raise APIError(f"Failed to setup API client: {e}") from e

    def _build_mcp_headers(self) -> dict[str, dict[str, str]]:
        """Build MCP headers based on configuration.

        Returns:
            Dictionary of MCP server headers, or empty dict if none configured.
        """
        # Use new MCP headers configuration if available and enabled
        if (
            self.config.mcp_headers
            and self.config.mcp_headers.enabled
            and self.config.mcp_headers.servers
        ):
            mcp_headers = {}
            for server_name, server_config in self.config.mcp_headers.servers.items():
                # Get token from environment variable
                token = os.getenv(server_config.env_var)
                if not token:
                    logger.warning(
                        "Environment variable '%s' not found "
                        "for MCP server '%s'. Skipping authentication.",
                        server_config.env_var,
                        server_name,
                    )
                    continue

                # Set up bearer auth headers
                header_name = server_config.header_name or "Authorization"
                header_value = f"Bearer {token}"

                mcp_headers[server_name] = {header_name: header_value}

            if not mcp_headers:
                # Fallback to API_KEY if MCP headers are enabled but no credentials found
                api_key = os.getenv("API_KEY")
                if not api_key:
                    raise APIError(
                        "MCP headers are enabled, but no valid server credentials were resolved "
                        "and no API_KEY environment variable is set. Check mcp_headers.servers "
                        "and required environment variables, or set API_KEY as fallback."
                    )
                # Return empty dict to signal fallback to API_KEY authentication
                return {}
            return mcp_headers

        # No MCP headers configured
        return {}

    def query(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        attachments: Optional[list[str]] = None,
        extra_request_params: Optional[dict[str, Any]] = None,
    ) -> APIResponse:
        """Query the API using the configured endpoint type.

        Args:
            query: The question/query to ask
            conversation_id: Optional conversation ID for context
            attachments: Optional list of attachments
            extra_request_params: Optional per-turn extra params (overrides system defaults)

        Returns:
            APIResponse with Response, Tool calls, Conversation ID
        """
        if not self.client:
            raise APIError("API client not initialized")

        try:
            api_request = self._prepare_request(
                query, conversation_id, attachments, extra_request_params
            )
            if self.config.cache_enabled:
                cached_response = self._get_cached_response(api_request)
                if cached_response is not None:
                    logger.debug("Returning cached response for query: '%s'", query)
                    return cached_response

            if self.config.endpoint_type == "streaming":
                response = self._streaming_query_with_retry(api_request)
            elif self.config.endpoint_type == "infer":
                response = self._rlsapi_infer_query_with_retry(api_request)
            elif self.config.endpoint_type == "responses":
                response = self._responses_query_with_retry(api_request)
            elif self.config.endpoint_type == "sca_stream":
                response = self._sca_stream_query_with_retry(api_request)
            else:
                response = self._standard_query_with_retry(api_request)

            if self.config.cache_enabled:
                self._add_response_to_cache(api_request, response)

            return response
        except RetryError as e:
            raise APIError(
                f"Maximum retry attempts ({self.config.num_retries}) reached "
                "due to retryable server errors (transport failures, HTTP 429/5xx)."
            ) from e

    def _prepare_request(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        attachments: Optional[list[str]] = None,
        extra_request_params: Optional[dict[str, Any]] = None,
    ) -> APIRequest:
        """Prepare API request with common parameters."""
        # Merge extra params: system defaults, then per-turn overrides
        resolved_extra = {**(self.config.extra_request_params or {})}
        if extra_request_params:
            resolved_extra.update(extra_request_params)
        if self.config.auto_approve and self.config.endpoint_type == "streaming":
            # OLS defaults to plain text, which does not carry parseable approvals.
            if (
                resolved_extra.setdefault("media_type", "application/json")
                != "application/json"
            ):
                raise APIError(
                    "OLS auto_approve requires media_type='application/json'"
                )
        return APIRequest.create(
            query=query,
            provider=self.config.provider,
            model=self.config.model,
            conversation_id=conversation_id,
            system_prompt=self.config.system_prompt,
            attachments=attachments,
            extra_request_params=resolved_extra or None,
        )

    @staticmethod
    def _serialize_request(api_request: APIRequest) -> dict[str, Any]:
        """Serialize API request, flattening extra_request_params into the payload."""
        payload = api_request.model_dump(exclude_none=True)
        extra = payload.pop("extra_request_params", None)
        if extra:
            reserved = set(APIRequest.model_fields)
            for key, value in extra.items():
                if key not in reserved and key not in payload:
                    payload[key] = value
        try:
            json.dumps(payload)
        except TypeError as e:
            raise ValueError(
                "extra_request_params must contain only JSON-serializable values"
            ) from e
        return payload

    def _standard_query(self, api_request: APIRequest) -> APIResponse:
        """Query the API using non-streaming endpoint with retry on 429."""
        if not self.client:
            raise APIError("HTTP client not initialized")
        with self._query_error_handler("standard"):
            response = self.client.post(
                f"/{self.config.version}/query",
                json=self._serialize_request(api_request),
            )
            response.raise_for_status()

            response_data = response.json()
            if "response" not in response_data:
                raise APIError("API response missing 'response' field")

            # Format tool calls to match streaming endpoint format
            # Currently only compatible with OLS
            # Convert list[dict] to list[list[dict]] format
            if "tool_calls" in response_data and response_data["tool_calls"]:
                raw_tool_calls = response_data["tool_calls"]
                formatted_tool_calls = []

                # Convert list[dict] to list[list[dict]] format
                for tool_call in raw_tool_calls:
                    if isinstance(tool_call, dict):
                        formatted_tool: dict[str, object] = {
                            "tool_name": tool_call.get("tool_name")
                            or tool_call.get("name")  # Current OLS
                            or "",
                            "arguments": tool_call.get("arguments")
                            or tool_call.get("args")  # Current OLS
                            or {},
                        }
                        # Capture tool result if present (optional field)
                        result = tool_call.get("result")
                        if result is not None:
                            formatted_tool["result"] = result
                        formatted_tool_calls.append([formatted_tool])

                response_data["tool_calls"] = formatted_tool_calls

            return APIResponse.from_raw_response(response_data)

    def _streaming_query(self, api_request: APIRequest) -> APIResponse:
        """Query the API using streaming endpoint."""
        if not self.client:
            raise APIError("HTTP client not initialized")
        with self._query_error_handler("streaming"):
            with self.client.stream(
                "POST",
                f"/{self.config.version}/streaming_query",
                json=self._serialize_request(api_request),
            ) as response:
                self._handle_response_errors(response)
                if self.config.auto_approve:
                    media_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )
                    if media_type not in ("application/json", "text/event-stream"):
                        raise APIError(
                            "OLS auto_approve requires a structured streaming response "
                            "(application/json or text/event-stream), not plain text"
                        )
                raw_data = parse_streaming_response(
                    response,
                    auto_approve=self.config.auto_approve,
                    on_approval_required=(
                        self._approve_tool if self.config.auto_approve else None
                    ),
                )
                return APIResponse.from_raw_response(raw_data)

    def _approve_tool(self, approval_id: str) -> None:
        """Approve an OLS tool with the streaming request's authenticated client."""
        if self.client is None:
            raise _ToolApprovalError("API client not initialized for tool approval")
        try:
            response = self.client.post(
                f"/{self.config.version}/tool-approvals/decision",
                json={"approval_id": approval_id, "approved": True},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise _ToolApprovalError(
                f"OLS tool approval failed (HTTP {error.response.status_code}); "
                "the conversation will not be retried"
            ) from error
        except httpx.RequestError as error:
            raise _ToolApprovalError(
                "OLS tool approval transport failure; the decision may have been "
                "applied and the conversation will not be retried"
            ) from error
        logger.info("OLS tool approval submitted successfully")

    def _build_infer_request(self, api_request: APIRequest) -> dict[str, object]:
        """Build request payload for the RLSAPI /infer endpoint.

        Converts the standard APIRequest into the infer-specific format,
        renaming 'query' to 'question' and adding 'include_metadata'.

        Args:
            api_request: The prepared API request.

        Returns:
            Dictionary suitable for posting to the /infer endpoint.
        """
        request_data = api_request.model_dump(exclude_none=True)
        # `extra_request_params` are not forwarded to `/infer` — the
        # endpoint only accepts `question` and `include_metadata`.
        infer_request: dict[str, object] = {
            "question": request_data.pop("query"),
            "include_metadata": True,
        }
        logger.debug(
            "RLSAPI infer request URL: /api/lightspeed/%s/infer",
            self.config.version,
        )
        logger.debug(
            "RLSAPI infer request: version=%s, include_metadata=%s, "
            "question_length=%d",
            self.config.version,
            True,
            len(str(infer_request.get("question", ""))),
        )
        return infer_request

    def _extract_infer_data(self, response_data: dict[str, Any]) -> None:
        """Extract and promote fields from the infer response 'data' envelope.

        Mutates response_data in place, mapping nested data fields
        (text, request_id, tokens, tool_calls, tool_results) to the
        top-level keys expected by APIResponse.from_raw_response().

        Args:
            response_data: The raw JSON response dict to update.
        """
        if "data" not in response_data:
            return
        data = response_data["data"]
        if "text" in data:
            response_data["response"] = data["text"]
        if "request_id" in data:
            response_data["conversation_id"] = data["request_id"]
        if "input_tokens" in data:
            response_data["input_tokens"] = data["input_tokens"]
        if "output_tokens" in data:
            response_data["output_tokens"] = data["output_tokens"]
        if "tool_calls" in data:
            response_data["tool_calls"] = data["tool_calls"]
        if "tool_results" in data:
            tool_results = data["tool_results"]
            rag_chunks: list[dict[str, str]] = []
            for result in tool_results:
                if result.get("type") == "mcp_call":
                    content = result.get("content")
                    if not isinstance(content, str) or not content:
                        logger.warning(
                            "Skipping mcp_call tool result with missing or "
                            "non-string content: %r",
                            content,
                        )
                        continue
                    rag_chunks.extend(
                        [{"content": chunk} for chunk in content.split("---")]
                    )
            response_data["rag_chunks"] = rag_chunks

    def _format_infer_tool_calls(self, response_data: dict[str, Any]) -> None:
        """Format infer endpoint tool calls to standard list[list[dict]] format.

        Converts raw tool_call dicts (with 'name'/'args' keys) to the
        normalised format used by APIResponse, and matches each call to
        its corresponding tool_result by ID when available.

        Args:
            response_data: The raw JSON response dict to update in place.
        """
        if "tool_calls" not in response_data or not response_data["tool_calls"]:
            return
        raw_tool_calls = response_data["tool_calls"]
        formatted_tool_calls = []
        for tool_call in raw_tool_calls:
            if isinstance(tool_call, dict):
                formatted_tool: dict[str, object] = {
                    "tool_name": tool_call.get("name", ""),
                    "arguments": tool_call.get("args", {}),
                }
                if "tool_results" in response_data.get("data", {}):
                    tool_call_id = tool_call.get("id")
                    matching_result = next(
                        (
                            r
                            for r in response_data["data"]["tool_results"]
                            if r.get("id") == tool_call_id
                        ),
                        None,
                    )
                    if matching_result:
                        formatted_tool["result"] = matching_result.get(
                            "content", matching_result.get("status", "")
                        )
                        formatted_tool["status"] = matching_result.get("status", "")
                formatted_tool_calls.append([formatted_tool])
        response_data["tool_calls"] = formatted_tool_calls

    def _rlsapi_infer_query(self, api_request: APIRequest) -> APIResponse:
        """Query the RLSAPI /infer endpoint for tool call and RAG metadata.

        The infer endpoint uses a different request/response format than
        the standard query/streaming endpoints, converting "query" to
        "question" and parsing tool_calls and rag_chunks from tool_results.

        Args:
            api_request: The prepared API request.

        Returns:
            APIResponse with response text, tool calls, and RAG contexts.

        Raises:
            APIError: If the request fails or response is invalid.
        """
        if not self.client:
            raise APIError("HTTP client not initialized")
        with self._query_error_handler("infer"):
            infer_request = self._build_infer_request(api_request)

            response = self.client.post(
                f"/api/lightspeed/{self.config.version}/infer",
                json=infer_request,
            )
            response.raise_for_status()

            response_data = response.json()
            self._extract_infer_data(response_data)

            if "response" not in response_data:
                raise APIError("API response missing 'response' field")

            self._format_infer_tool_calls(response_data)

            return APIResponse.from_raw_response(response_data)

    def _build_responses_request(self, api_request: APIRequest) -> dict[str, Any]:
        """Build request payload for the /responses endpoint.

        Maps APIRequest fields to the OpenAI Responses API format and merges
        any extra_request_params (e.g. explicit tools, store, stream) on top.

        Args:
            api_request: The prepared API request.

        Returns:
            Dictionary suitable for posting to the /responses endpoint.
        """
        # Combine provider and model into a single "provider/model" string
        if api_request.provider and api_request.model:
            model_str = f"{api_request.provider}/{api_request.model}"
        else:
            model_str = api_request.model or api_request.provider

        payload: dict[str, Any] = {"input": api_request.query}
        if model_str:
            payload["model"] = model_str
        if api_request.system_prompt:
            payload["instructions"] = api_request.system_prompt
        if api_request.conversation_id:
            payload["conversation"] = api_request.conversation_id

        # Merge extra_request_params last so callers can override or add fields
        # (e.g. tools, store, stream). Reserved response-payload keys are not
        # blocked here — extra_request_params takes explicit precedence.
        if api_request.extra_request_params:
            for key, value in api_request.extra_request_params.items():
                payload[key] = value

        return payload

    @staticmethod
    def _parse_mcp_call_item(item: dict[str, Any]) -> dict[str, Any]:
        """Parse a single mcp_call output item into a tool call dict.

        Args:
            item: A single output item with type 'mcp_call'.

        Returns:
            Tool call dict with tool_name, arguments, and optional result/error.
        """
        raw_args = item.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except (json.JSONDecodeError, ValueError):
                raw_args = {}
        tool_call: dict[str, Any] = {
            "tool_name": item.get("name", ""),
            "arguments": raw_args,
        }
        output = item.get("output")
        if output is not None:
            tool_call["result"] = output
        error = item.get("error")
        if error is not None:
            tool_call["error"] = error
        return tool_call

    def _extract_responses_data(self, response_data: dict[str, Any]) -> None:
        """Extract and promote fields from the /responses endpoint response.

        Mutates response_data in place, mapping OpenAI Responses API fields
        to the top-level keys expected by APIResponse.from_raw_response().

        Args:
            response_data: The raw JSON response dict to update.
        """
        if "output_text" in response_data:
            response_data["response"] = response_data["output_text"]
        if "conversation" in response_data:
            response_data["conversation_id"] = response_data["conversation"]
        usage = response_data.get("usage", {})
        if "input_tokens" in usage:
            response_data["input_tokens"] = usage["input_tokens"]
        if "output_tokens" in usage:
            response_data["output_tokens"] = usage["output_tokens"]

        # Collect RAG chunks and tool calls from output items
        rag_chunks: list[dict[str, str]] = []
        tool_calls: list[list[dict[str, Any]]] = []
        for item in response_data.get("output", []):
            item_type = item.get("type")
            if item_type == "file_search_call":
                for result in item.get("results", []):
                    text = result.get("text")
                    if text:
                        rag_chunks.append({"content": text})
                tool_calls.append(
                    [
                        {
                            "tool_name": "file_search",
                            "arguments": {"queries": item.get("queries", [])},
                        }
                    ]
                )
            elif item_type == "mcp_call":
                tool_calls.append([self._parse_mcp_call_item(item)])
        if rag_chunks:
            response_data["rag_chunks"] = rag_chunks
        if tool_calls:
            response_data["tool_calls"] = tool_calls

    def _responses_query(self, api_request: APIRequest) -> APIResponse:
        """Query the /responses endpoint.

        Uses the OpenAI Responses API request/response format, adapting fields
        to and from the internal APIRequest/APIResponse models.

        Args:
            api_request: The prepared API request.

        Returns:
            APIResponse with response text, token counts, and RAG contexts.

        Raises:
            APIError: If the request fails or response is invalid.
        """
        if not self.client:
            raise APIError("HTTP client not initialized")
        with self._query_error_handler("responses"):
            responses_request = self._build_responses_request(api_request)

            if responses_request.get("stream"):
                with self.client.stream(
                    "POST",
                    f"/{self.config.version}/responses",
                    json=responses_request,
                ) as response:
                    self._handle_response_errors(response)
                    raw_data = parse_responses_streaming(response)
                    return APIResponse.from_raw_response(raw_data)

            response = self.client.post(
                f"/{self.config.version}/responses",
                json=responses_request,
            )
            response.raise_for_status()

            response_data = response.json()
            self._extract_responses_data(response_data)

            if "response" not in response_data:
                raise APIError("API response missing 'response' field")

            return APIResponse.from_raw_response(response_data)

    def _sca_stream_query(self, api_request: APIRequest) -> APIResponse:
        """Query the SCA agent API using its streaming chat endpoint.

        Translates the internal APIRequest into the SCA request format
        and adapts the SCA response back to APIResponse.

        The SCA endpoint accepts:
            POST /api/v1/chat/stream
            {conversation_id, message, action, pcm_session_id, attachment_uuids}

        And returns a streaming or plain-text response (string body).
        """
        if not self.client:
            raise APIError("HTTP client not initialized")

        sca_payload = self._serialize_sca_request(api_request)

        with self._query_error_handler("sca_stream"):
            stream_result = self._execute_sca_request(sca_payload)
            # Prefer the server-returned ID, then fall back to the ID
            # already present in the request (from a previous turn)
            conversation_id = (
                stream_result.conversation_id
                or sca_payload.get("conversation_id")
                or api_request.conversation_id
            )
            if not conversation_id:
                raise APIError(
                    "SCA server did not return a conversation_id. "
                    "Multi-turn follow-up is not possible for this response."
                )
            # Enrich tool calls with search_knowledge_base args from trace API
            observations = self._fetch_trace_observations_until_ready(
                stream_result, conversation_id
            )
            enrich_from_trace(stream_result, observations)
            contexts = resolve_sca_contexts(stream_result, conversation_id)
            return APIResponse(
                response=stream_result.text.strip(),
                conversation_id=conversation_id,
                tool_calls=stream_result.tool_calls,
                contexts=contexts,
                input_tokens=0,
                output_tokens=0,
            )

    def _serialize_sca_request(self, api_request: APIRequest) -> dict[str, Any]:
        """Translate an internal APIRequest to the SCA chat/stream payload."""
        attachment_uuids: list[str] = []
        if api_request.attachments:
            attachment_uuids = [att.content for att in api_request.attachments]

        extra = api_request.extra_request_params or {}

        payload: dict[str, Any] = {
            "message": api_request.query,
        }
        if "action" in extra:
            payload["action"] = extra["action"]
        if api_request.conversation_id:
            payload["conversation_id"] = api_request.conversation_id
        if attachment_uuids:
            payload["attachment_uuids"] = attachment_uuids
        if "pcm_session_id" in extra:
            payload["pcm_session_id"] = extra["pcm_session_id"]

        return payload

    def _fetch_trace_observations_until_ready(
        self,
        stream_result: SCAStreamResult,
        conversation_id: str,
    ) -> list[dict[str, Any]]:
        """Fetch trace observations, re-fetching while they are not yet ingested.

        Only re-fetches when search_knowledge_base ran (so observations are
        expected) and the trace API returned none, backing off per
        ``SCA_TRACE_RETRY_DELAYS``.

        Returns:
            List of observation dicts, or empty list if none became available.
        """
        observations = self._fetch_trace_observations(
            stream_result.trace_id, conversation_id
        )
        if observations or not has_kb_search(stream_result.tool_calls):
            return observations

        for attempt, delay in enumerate(SCA_TRACE_RETRY_DELAYS, start=1):
            logger.info(
                "Trace observations not available yet for conversation %s; "
                "re-fetching in %.1fs (attempt %d/%d)",
                conversation_id,
                delay,
                attempt,
                len(SCA_TRACE_RETRY_DELAYS),
            )
            time.sleep(delay)
            observations = self._fetch_trace_observations(
                stream_result.trace_id, conversation_id
            )
            if observations:
                return observations
        return observations

    def _fetch_trace_observations(
        self,
        trace_id: str | None,
        conversation_id: str,
    ) -> list[dict[str, Any]]:
        """GET tool observations from the SCA trace API.

        Returns:
            List of observation dicts, or empty list on failure.
        """
        if not self.client:
            return []

        params: dict[str, str] = {
            "type": "TOOL",
            "observation_name": "search_knowledge_base",
            "include_raw_metadata": "true",
        }
        if trace_id:
            params["trace_id"] = trace_id
        else:
            params["session_id"] = conversation_id

        try:
            resp = self.client.get(
                f"/api/{self.config.version}/traces",
                params=params,
                headers=self._sca_auth_headers(),
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError, APIError):
            logger.warning(
                "Failed to fetch trace observations for conversation %s",
                conversation_id,
                exc_info=True,
            )
            return []

        if isinstance(data, list):
            return data
        return data.get("observations") or data.get("data", [])

    def _execute_sca_request(self, sca_payload: dict[str, Any]) -> SCAStreamResult:
        """Execute the request and return the parsed stream result."""
        if not self.client:
            raise APIError("HTTP client not initialized")

        headers = {"Accept": "text/event-stream", **self._sca_auth_headers()}
        with self.client.stream(
            "POST",
            f"/api/{self.config.version}/chat/stream",
            json=sca_payload,
            headers=headers,
        ) as response:
            self._handle_response_errors(response)

            content_type = response.headers.get("content-type", "").split(";")[0]
            if content_type.strip().lower() == "text/event-stream":
                return read_sca_stream(response)

            response.read()
            text = response.text.strip()
            if not text:
                raise APIError("SCA plain-text response was empty")
            return SCAStreamResult(text=text)

    def _sca_auth_headers(self) -> dict[str, str]:
        """Return the current SCA bearer header when refresh auth is enabled."""
        if self._token_manager is None:
            return {}
        return {"Authorization": f"Bearer {self._token_manager.get_token()}"}

    def _handle_response_errors(self, response: httpx.Response) -> None:
        """Handle HTTP response errors for streaming endpoint."""
        if response.status_code != 200:
            error_msg = self._extract_error_message(response)
            raise httpx.HTTPStatusError(
                message=f"Agent API error: {response.status_code} - {error_msg}",
                request=response.request,
                response=response,
            )

    def _extract_error_message(self, response: httpx.Response) -> str:
        """Extract error message from response."""
        try:
            error_content = response.read().decode("utf-8")
            error_data = json.loads(error_content)

            if isinstance(error_data, dict) and "detail" in error_data:
                detail = error_data["detail"]
                if isinstance(detail, dict):
                    response_msg = detail.get("response", "")
                    cause_msg = detail.get("cause", "")
                    return (
                        f"{response_msg} - {cause_msg}" if cause_msg else response_msg
                    )
                return str(detail)
            return error_content
        except (json.JSONDecodeError, KeyError, TypeError):
            return (
                response.read().decode("utf-8")
                if hasattr(response, "read")
                else "Unknown error"
            )

    @contextmanager
    def _query_error_handler(self, endpoint_type: str) -> Generator[None, None, None]:
        """Wrap query execution with unified error handling."""
        try:
            yield
        except httpx.TimeoutException as e:
            raise APIError(
                f"API {endpoint_type} query timeout after "
                f"{self.config.timeout} seconds"
            ) from e
        except httpx.HTTPStatusError as e:
            if _is_retryable_server_error(e):
                raise
            raise APIError(
                f"API error: {e.response.status_code} - {e.response.text}"
            ) from e
        except ValueError as e:
            raise APIError(f"Response validation error: {e}") from e
        except APIError:
            raise
        except Exception as e:
            raise APIError(f"Unexpected error in {endpoint_type} query: {e}") from e

    def _get_cache_key(self, request: APIRequest) -> str:
        """Get cache key for the query."""
        # Note, python hash is initialized randomly so can't be used here
        request_dict = request.model_dump()
        keys_to_hash = [
            "query",
            "provider",
            "model",
            "system_prompt",
            "attachments",
        ]
        parts = [str(request_dict[k]) for k in keys_to_hash]

        # Add individual extra_request_params keys in sorted order
        # for deterministic cache keys
        extra = request_dict.get("extra_request_params")
        if extra:
            for key in sorted(extra):
                parts.append(f"{key}={extra[key]}")

        str_request = ",".join(parts)
        cache_key = hashlib.sha256(str_request.encode()).hexdigest()
        if self.config.auto_approve and self.config.endpoint_type == "streaming":
            return "ols-auto-approve:true:" + cache_key
        return cache_key

    def _add_response_to_cache(
        self, request: APIRequest, response: APIResponse
    ) -> None:
        """Add answer to disk cache."""
        if self.cache is None:
            raise RuntimeError("cache is None, but used")
        key = self._get_cache_key(request)
        self.cache[key] = response

    def _get_cached_response(self, request: APIRequest) -> APIResponse | None:
        """Get answer from the disk cache."""
        if self.cache is None:
            raise RuntimeError("cache is None, but used")
        key = self._get_cache_key(request)
        cached_response = cast(APIResponse | None, self.cache.get(key))

        # Zero out token counts for cached responses since no API call was made
        if cached_response is not None:
            cached_response.input_tokens = 0
            cached_response.output_tokens = 0

        return cached_response

    def close(self) -> None:
        """Close API client."""
        if self.client:
            self.client.close()
