"""Unit tests for APIClient SCA stream trace re-fetching."""

import json
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api import client as client_module
from lightspeed_evaluation.core.api import sca_parser
from lightspeed_evaluation.core.api.client import APIClient
from lightspeed_evaluation.core.models import APIConfig

ARTICLE = (
    "1. [How to configure CUPS](https://access.redhat.com/kb/388373)\n"
    "Configure CUPS with the smb backend."
)
OBSERVATION = {
    "name": "search_knowledge_base",
    "input": json.dumps({"query": "cups smb"}),
    "output": json.dumps(
        {"update": {"messages": [{"content": f"Found 1 article:\n\n{ARTICLE}"}]}}
    ),
}


def _sse_body(with_kb_search: bool, trace_id: Optional[str] = "trace-1") -> str:
    """Build an SCA SSE stream body (without a trace_id if it is None)."""
    start: dict[str, Any] = {"event": "start", "conversation_id": "conv-1"}
    if trace_id:
        start["trace_id"] = trace_id
    events: list[dict[str, Any]] = [start]
    if with_kb_search:
        events.append({"event": "tool_call", "data": {"name": "search_knowledge_base"}})
    events.append({"event": "token", "data": "Use the smb backend."})
    events.append({"event": "end"})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


@pytest.fixture(name="sca_config")
def sca_config_fixture() -> APIConfig:
    """Create an API config for the SCA stream endpoint."""
    return APIConfig(
        enabled=True,
        api_base="http://localhost:8080",
        version="v1",
        endpoint_type="sca_stream",
        timeout=30,
        cache_enabled=False,
    )


def _make_client(
    mocker: MockerFixture,
    trace_responses: list[Any],
    with_kb_search: bool = True,
    trace_id: Optional[str] = "trace-1",
) -> list[httpx.Request]:
    """Route APIClient HTTP traffic to a mock transport.

    Each item of ``trace_responses`` answers one trace request: a list of
    observations (HTTP 200), or an int HTTP error status.

    Returns:
        List that collects every trace API request made.
    """
    trace_requests: list[httpx.Request] = []
    remaining = list(trace_responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=_sse_body(with_kb_search, trace_id),
            )
        trace_requests.append(request)
        body = remaining.pop(0) if remaining else []
        if isinstance(body, int):
            return httpx.Response(body)
        return httpx.Response(200, json=body)

    real_client = httpx.Client
    transport = httpx.MockTransport(handler)
    mocker.patch.object(
        client_module.httpx,
        "Client",
        side_effect=lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    return trace_requests


class TestScaTraceRefetch:
    """Tests for re-fetching trace observations that are not yet ingested."""

    def test_returns_first_fetch_without_retry(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """Observations available immediately are used without sleeping."""
        sleep = mocker.patch.object(sca_parser.time, "sleep")
        trace_requests = _make_client(mocker, [[OBSERVATION]])

        result = APIClient(sca_config).query("How do I print to Windows?")

        assert len(trace_requests) == 1
        assert trace_requests[0].url.params["trace_id"] == "trace-1"
        sleep.assert_not_called()
        assert result.contexts == [ARTICLE]

    def test_refetches_until_observations_arrive(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """Empty trace results are re-fetched with backoff until data appears."""
        sleep = mocker.patch.object(sca_parser.time, "sleep")
        trace_requests = _make_client(mocker, [[], [], [OBSERVATION]])

        result = APIClient(sca_config).query("How do I print to Windows?")

        assert len(trace_requests) == 3
        assert [c.args[0] for c in sleep.call_args_list] == list(
            sca_parser.SCA_TRACE_RETRY_DELAYS[:2]
        )
        assert result.contexts == [ARTICLE]
        assert result.tool_calls[0][0]["arguments"] == {"query": "cups smb"}

    def test_gives_up_after_all_retries(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """Contexts stay empty when observations never arrive.

        The response is marked authoritative so the amender clears dataset
        contexts instead of scoring against them.
        """
        sleep = mocker.patch.object(sca_parser.time, "sleep")
        trace_requests = _make_client(mocker, [])

        result = APIClient(sca_config).query("How do I print to Windows?")

        retries = len(sca_parser.SCA_TRACE_RETRY_DELAYS)
        assert len(trace_requests) == retries + 1
        assert sleep.call_count == retries
        assert not result.contexts
        assert result.contexts_authoritative

    def test_no_retry_without_kb_search(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """No re-fetch when search_knowledge_base never ran."""
        sleep = mocker.patch.object(sca_parser.time, "sleep")
        trace_requests = _make_client(mocker, [], with_kb_search=False)

        APIClient(sca_config).query("Hello")

        assert len(trace_requests) == 1
        sleep.assert_not_called()

    def test_failed_trace_request_is_not_retried(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """A genuine trace API error is not retried; the turn gets no contexts."""
        sleep = mocker.patch.object(sca_parser.time, "sleep")
        trace_requests = _make_client(mocker, [500])

        result = APIClient(sca_config).query("How do I print to Windows?")

        assert len(trace_requests) == 1
        sleep.assert_not_called()
        assert not result.contexts

    def test_first_turn_without_trace_id_queries_by_session(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """Without a trace_id, a first turn's observations are fetched by session."""
        trace_requests = _make_client(mocker, [[OBSERVATION]], trace_id=None)

        result = APIClient(sca_config).query("How do I print to Windows?")

        assert len(trace_requests) == 1
        assert trace_requests[0].url.params["session_id"] == "conv-1"
        assert result.contexts == [ARTICLE]

    def test_follow_up_turn_without_trace_id_skips_session_observations(
        self,
        sca_config: APIConfig,
        mocker: MockerFixture,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A follow-up turn without a trace_id doesn't use session-wide results."""
        trace_requests = _make_client(mocker, [[OBSERVATION]], trace_id=None)

        result = APIClient(sca_config).query("And for macOS?", conversation_id="conv-1")

        assert not trace_requests
        assert not result.contexts
        assert "No trace_id for follow-up turn" in caplog.text


class TestScaResponseCaching:
    """Tests for caching SCA responses only when their evidence is complete."""

    @staticmethod
    def _cached_client(sca_config: APIConfig, tmp_path: Path) -> APIClient:
        """Create an SCA client with the response cache enabled."""
        config = sca_config.model_copy(
            update={"cache_enabled": True, "cache_dir": str(tmp_path)}
        )
        return APIClient(config)

    def test_response_missing_trace_results_is_not_cached(
        self, sca_config: APIConfig, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        """A search without trace results is not cached, so a later run retries."""
        mocker.patch.object(sca_parser.time, "sleep")
        _make_client(mocker, [])
        client = self._cached_client(sca_config, tmp_path)

        client.query("How do I print to Windows?")

        assert client.cache is not None
        assert not list(client.cache.iterkeys())

    def test_complete_response_is_cached_under_sca_key(
        self, sca_config: APIConfig, mocker: MockerFixture, tmp_path: Path
    ) -> None:
        """A complete response is cached under the SCA article-contexts key."""
        _make_client(mocker, [[OBSERVATION]])
        client = self._cached_client(sca_config, tmp_path)

        client.query("How do I print to Windows?")

        assert client.cache is not None
        keys = list(client.cache.iterkeys())
        assert len(keys) == 1
        assert str(keys[0]).startswith("sca-article-contexts:")
