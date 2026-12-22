"""Unit tests for APIClient SCA stream trace re-fetching."""

import json
from typing import Any

import httpx
import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api import client as client_module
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


def _sse_body(with_kb_search: bool) -> str:
    """Build an SCA SSE stream body."""
    events: list[dict[str, Any]] = [
        {"event": "start", "conversation_id": "conv-1", "trace_id": "trace-1"}
    ]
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
    trace_responses: list[list[dict[str, Any]]],
    with_kb_search: bool = True,
) -> list[httpx.Request]:
    """Route APIClient HTTP traffic to a mock transport.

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
                text=_sse_body(with_kb_search),
            )
        trace_requests.append(request)
        body = remaining.pop(0) if remaining else []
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
        sleep = mocker.patch.object(client_module.time, "sleep")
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
        sleep = mocker.patch.object(client_module.time, "sleep")
        trace_requests = _make_client(mocker, [[], [], [OBSERVATION]])

        result = APIClient(sca_config).query("How do I print to Windows?")

        assert len(trace_requests) == 3
        assert [c.args[0] for c in sleep.call_args_list] == list(
            client_module.SCA_TRACE_RETRY_DELAYS[:2]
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
        sleep = mocker.patch.object(client_module.time, "sleep")
        trace_requests = _make_client(mocker, [])

        result = APIClient(sca_config).query("How do I print to Windows?")

        retries = len(client_module.SCA_TRACE_RETRY_DELAYS)
        assert len(trace_requests) == retries + 1
        assert sleep.call_count == retries
        assert not result.contexts
        assert result.contexts_authoritative

    def test_no_retry_without_kb_search(
        self, sca_config: APIConfig, mocker: MockerFixture
    ) -> None:
        """No re-fetch when search_knowledge_base never ran."""
        sleep = mocker.patch.object(client_module.time, "sleep")
        trace_requests = _make_client(mocker, [], with_kb_search=False)

        APIClient(sca_config).query("Hello")

        assert len(trace_requests) == 1
        sleep.assert_not_called()
