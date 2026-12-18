"""Test OLS streaming approvals without a live service."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api.client import APIClient
from lightspeed_evaluation.core.api.streaming_parser import parse_streaming_response
from lightspeed_evaluation.core.models import APIConfig
from lightspeed_evaluation.core.models.agents import HttpApiAgentConfig
from lightspeed_evaluation.core.system.exceptions import APIError
from lightspeed_evaluation.pipeline.evaluation.driver import HttpApiDriver


def approval_event(approval_id: Any) -> str:
    """Encode the approval event emitted by OLS streaming_query."""
    return "data: " + json.dumps(
        {"event": "approval_required", "data": {"approval_id": approval_id}}
    )


@pytest.mark.parametrize("approval_id", [None, "", " ", 12, {}, []])
def test_invalid_approval_id(approval_id: Any, mocker: MockerFixture) -> None:
    """Reject malformed approval IDs before invoking the callback."""
    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.return_value = [approval_event(approval_id)]
    callback = mocker.Mock()
    with pytest.raises(ValueError, match="approval_id"):
        parse_streaming_response(response, callback)
    callback.assert_not_called()


def test_approval_is_immediate_and_deduplicated(mocker: MockerFixture) -> None:
    """Resolve each approval before advancing the stream; ignore repeated IDs."""
    approved: list[str] = []

    def lines() -> Iterator[str]:
        yield 'data: {"event":"start","data":{"conversation_id":"conversation"}}'
        yield approval_event("one")
        assert approved == ["one"]
        yield approval_event("one")
        yield approval_event("two")
        assert approved == ["one", "two"]
        yield 'data: {"event":"token","data":{"token":"Done"}}'
        yield 'data: {"event":"end","data":{}}'

    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.side_effect = lines
    assert parse_streaming_response(response, approved.append)["response"] == "Done"


@pytest.mark.parametrize(
    "decision_status",
    [200, 401, 403, 404, 409, 429, 500, 502, 503, 504, "connect", "timeout"],
)
def test_approval_http_protocol_and_no_replay(
    decision_status: int | str, mocker: MockerFixture
) -> None:
    """Use the same authenticated client and never replay after approval errors."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer test-user"
        if request.url.path == "/v1/streaming_query":
            payload = json.loads(request.content)
            assert "auto_approve" not in payload
            assert payload["media_type"] == "application/json"
            content = "\n\n".join(
                [
                    'data: {"event":"start","data":{"conversation_id":"conversation"}}',
                    approval_event("pending-id"),
                    'data: {"event":"token","data":{"token":"Done"}}',
                    'data: {"event":"end","data":{}}',
                ]
            )
            return httpx.Response(
                200, text=content, headers={"Content-Type": "application/json"}
            )
        assert request.url.path == "/v1/tool-approvals/decision"
        assert json.loads(request.content) == {
            "approval_id": "pending-id",
            "approved": True,
        }
        if decision_status == "connect":
            raise httpx.ConnectError("connection failed", request=request)
        if decision_status == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        assert isinstance(decision_status, int)
        return httpx.Response(decision_status, json=None)

    with httpx.Client(
        base_url="https://ols.example", transport=httpx.MockTransport(handler)
    ) as http:
        mocker.patch(
            "lightspeed_evaluation.core.api.client.httpx.Client", return_value=http
        )
        mocker.patch.dict("os.environ", {"API_KEY": "test-user"})
        client = APIClient(APIConfig(auto_approve=True, cache_enabled=False))
        if decision_status == 200:
            assert client.query("Investigate").response == "Done"
        else:
            with pytest.raises(APIError, match="OLS tool approval"):
                client.query("Investigate")
    assert len(requests) == 2


@pytest.mark.parametrize("per_turn", [False, True])
@pytest.mark.parametrize("media_type", ["text/plain", None, "text/event-stream"])
def test_incompatible_media_type_fails_before_request(
    per_turn: bool, media_type: str | None, mocker: MockerFixture
) -> None:
    """Reject incompatible OLS formats, including per-turn overrides, before I/O."""
    http = mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    params = {"media_type": media_type}
    client = APIClient(
        APIConfig(
            auto_approve=True,
            cache_enabled=False,
            extra_request_params=None if per_turn else params,
        )
    )
    with pytest.raises(APIError, match="media_type.*application/json"):
        client.query("Investigate", extra_request_params=params if per_turn else None)
    http.return_value.stream.assert_not_called()
    http.return_value.post.assert_not_called()
    client.close()


def test_plain_text_response_fails_before_body_read(mocker: MockerFixture) -> None:
    """Do not wait on a textual approval if the server ignored the JSON format."""
    body = mocker.MagicMock(spec=httpx.SyncByteStream)
    body.__iter__.side_effect = AssertionError("Must not read the incompatible body")
    handler = mocker.Mock(
        return_value=httpx.Response(
            200, headers={"Content-Type": "text/plain; charset=utf-8"}, stream=body
        )
    )
    with httpx.Client(
        base_url="https://ols.example", transport=httpx.MockTransport(handler)
    ) as http:
        mocker.patch(
            "lightspeed_evaluation.core.api.client.httpx.Client", return_value=http
        )
        client = APIClient(APIConfig(auto_approve=True, cache_enabled=False))
        with pytest.raises(APIError, match="structured streaming response"):
            client.query("Investigate")
    handler.assert_called_once()
    body.__iter__.assert_not_called()
    body.close.assert_called_once()


def test_approval_disabled_fails_fast(mocker: MockerFixture) -> None:
    """Do not silently wait for an approval the client cannot provide."""
    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.return_value = [approval_event("one")]
    with pytest.raises(ValueError, match="enable auto_approve"):
        parse_streaming_response(response)


@pytest.mark.parametrize("model", [APIConfig, HttpApiAgentConfig])
@pytest.mark.parametrize("endpoint", ["query", "infer", "responses", "sca_stream"])
def test_auto_approve_requires_streaming(model: Any, endpoint: str) -> None:
    """Reject approval configuration on unsupported endpoints."""
    assert model(endpoint_type=endpoint).auto_approve is False
    with pytest.raises(ValidationError, match="requires endpoint_type='streaming'"):
        model(endpoint_type=endpoint, auto_approve=True)


def test_driver_preserves_approval_config(mocker: MockerFixture) -> None:
    """Keep the option when converting agent config into the API client config."""
    factory = mocker.patch("lightspeed_evaluation.pipeline.evaluation.driver.APIClient")
    driver = HttpApiDriver({"type": "http_api", "auto_approve": True}, enabled=True)
    assert factory.call_args.args[0].auto_approve is True
    driver.close()
