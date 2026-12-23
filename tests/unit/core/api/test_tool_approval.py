"""Test OLS streaming approvals without a live service."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api.client import APIClient
from lightspeed_evaluation.core.api.streaming_parser import parse_streaming_response
from lightspeed_evaluation.core.models import APIConfig, APIResponse
from lightspeed_evaluation.core.models.agents import (
    AgentDefaultConfig,
    AgentsConfig,
    HttpApiAgentConfig,
)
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
        parse_streaming_response(response, callback, auto_approve=True)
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
    result = parse_streaming_response(response, approved.append, auto_approve=True)
    assert result["response"] == "Done"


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
    """Stop before advancing the stream when approval is explicitly disabled."""

    def lines() -> Iterator[str]:
        yield approval_event("one")
        pytest.fail("Must not advance the stream after disabled approval")

    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.side_effect = lines
    callback = mocker.Mock()
    with pytest.raises(ValueError, match="automatic approval is disabled"):
        parse_streaming_response(response, callback, auto_approve=False)
    callback.assert_not_called()


@pytest.mark.parametrize("event_data", [{"approval_id": "one"}, {}, None, [], "bad"])
def test_unset_approval_ignored(
    event_data: Any, mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """Warn and skip approval events, including malformed payloads, when unset."""
    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.return_value = [
        'data: {"event":"start","data":{"conversation_id":"conversation"}}',
        "data: " + json.dumps({"event": "approval_required", "data": event_data}),
        'data: {"event":"token","data":{"token":"Done"}}',
        'data: {"event":"end","data":{}}',
    ]
    callback = mocker.Mock()
    assert parse_streaming_response(response, callback)["response"] == "Done"
    assert "Ignoring OLS approval_required event: auto_approve is unset" in caplog.text
    callback.assert_not_called()


@pytest.mark.parametrize(
    "remaining_lines,error",
    [
        ([], "No final response"),
        (
            ['data: {"event":"token","data":{"token":"Partial"}}'],
            "Incomplete streaming output",
        ),
        (
            ['data: {"event":"error","data":{"token":"Approval timed out"}}'],
            "Streaming API error: Approval timed out",
        ),
    ],
)
def test_unset_approval_preserves_stream_errors(
    remaining_lines: list[str], error: str, mocker: MockerFixture
) -> None:
    """Ignoring approval must not hide stream errors or incomplete responses."""
    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.return_value = [
        'data: {"event":"start","data":{"conversation_id":"conversation"}}',
        approval_event("one"),
        *remaining_lines,
    ]
    with pytest.raises(ValueError, match=error):
        parse_streaming_response(response)


def test_enabled_approval_requires_callback(mocker: MockerFixture) -> None:
    """Fail clearly when approval is enabled without a decision callback."""
    response = mocker.Mock(spec=httpx.Response)
    response.iter_lines.return_value = [approval_event("one")]
    with pytest.raises(ValueError, match="no approval callback"):
        parse_streaming_response(response, auto_approve=True)


@pytest.mark.parametrize("model", [APIConfig, HttpApiAgentConfig])
@pytest.mark.parametrize("auto_approve", [None, False, True])
def test_auto_approve_optional(model: Any, auto_approve: bool | None) -> None:
    """Default to unset and preserve explicit approval settings."""
    assert model().auto_approve is None
    assert model(auto_approve=auto_approve).auto_approve is auto_approve


@pytest.mark.parametrize("model", [APIConfig, HttpApiAgentConfig])
@pytest.mark.parametrize(
    "endpoint", ["streaming", "query", "infer", "responses", "sca_stream"]
)
@pytest.mark.parametrize("auto_approve", [None, False, True])
def test_auto_approve_endpoint_warning(
    model: Any,
    endpoint: str,
    auto_approve: bool | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn only for configured approval settings on unsupported endpoints."""
    config = model(endpoint_type=endpoint, auto_approve=auto_approve)
    assert config.auto_approve is auto_approve
    if auto_approve is not None and endpoint != "streaming":
        assert f"auto_approve is ignored for endpoint_type={endpoint}" in caplog.text
    else:
        assert "auto_approve" not in caplog.text


@pytest.mark.parametrize(
    "endpoint,query_method",
    [
        ("query", "_standard_query_with_retry"),
        ("infer", "_rlsapi_infer_query_with_retry"),
        ("responses", "_responses_query_with_retry"),
        ("sca_stream", "_sca_stream_query_with_retry"),
    ],
)
@pytest.mark.parametrize("media_type", [None, "text/plain"])
@pytest.mark.parametrize("per_turn", [False, True])
def test_non_streaming_ignores_approval(
    endpoint: str,
    query_method: str,
    media_type: str | None,
    per_turn: bool,
    mocker: MockerFixture,
) -> None:
    """Ignore approval when preparing non-streaming requests and cache keys."""
    mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    mocker.patch("lightspeed_evaluation.core.api.client.Cache", return_value={})
    params = {"media_type": media_type} if media_type is not None else None
    client = APIClient(
        APIConfig(
            endpoint_type=endpoint,
            auto_approve=True,
            cache_enabled=True,
            extra_request_params=None if per_turn else params,
        )
    )
    response = APIResponse(response="Done", conversation_id="conversation")
    dispatch = mocker.patch.object(client, query_method, return_value=response)
    assert (
        client.query("Investigate", extra_request_params=params if per_turn else None)
        is response
    )
    assert dispatch.call_args.args[0].extra_request_params == params
    client.config.auto_approve = None
    assert (
        client.query("Investigate", extra_request_params=params if per_turn else None)
        is response
    )
    dispatch.assert_called_once()
    client.close()


@pytest.mark.parametrize("endpoint", ["query", "infer", "responses", "sca_stream"])
def test_driver_accepts_shared_approval(endpoint: str, mocker: MockerFixture) -> None:
    """Allow shared approval defaults when building a non-streaming HTTP driver."""
    factory = mocker.patch("lightspeed_evaluation.pipeline.evaluation.driver.APIClient")
    agents = AgentsConfig(
        default=AgentDefaultConfig(agent_config={"auto_approve": True}),
        agents={"chat": HttpApiAgentConfig(endpoint_type=endpoint)},
    )
    _, config = agents.resolve_agent_config("chat")
    driver = HttpApiDriver(config, enabled=True)
    assert factory.call_args.args[0].endpoint_type == endpoint
    assert factory.call_args.args[0].auto_approve is True
    driver.close()


def test_driver_preserves_approval_config(mocker: MockerFixture) -> None:
    """Keep the option when converting agent config into the API client config."""
    factory = mocker.patch("lightspeed_evaluation.pipeline.evaluation.driver.APIClient")
    driver = HttpApiDriver({"type": "http_api", "auto_approve": True}, enabled=True)
    assert factory.call_args.args[0].auto_approve is True
    driver.close()


def test_auto_approve_warns_when_ssl_verify_disabled(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """auto_approve with ssl_verify: false warns but still connects."""
    http = mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    with caplog.at_level("WARNING"):
        client = APIClient(
            APIConfig(auto_approve=True, ssl_verify=False, cache_enabled=False)
        )
    assert client.client is http.return_value
    assert http.call_args.kwargs["verify"] is False
    assert "TLS verification disabled" in caplog.text


def test_auto_approve_accepts_ca_cert_file(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    """A CA bundle path is used when ssl_verify is enabled."""
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("cert")
    http = mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    client = APIClient(
        APIConfig(
            auto_approve=True,
            ssl_cert_file=str(ca_file),
            cache_enabled=False,
        )
    )
    assert client.client is http.return_value
    assert http.call_args.kwargs["verify"] == str(ca_file)


def test_ssl_verify_false_wins_over_cert_file(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    """Explicit ssl_verify: false disables verification even with a CA file."""
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("cert")
    http = mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    APIClient(
        APIConfig(ssl_verify=False, ssl_cert_file=str(ca_file), cache_enabled=False)
    )
    assert http.call_args.kwargs["verify"] is False


def test_ssl_cert_file_must_exist(tmp_path: Path) -> None:
    """Reject a configured CA bundle that does not exist on disk."""
    with pytest.raises(ValueError, match="SSL certificate file not found"):
        HttpApiAgentConfig(ssl_verify=True, ssl_cert_file=str(tmp_path / "missing.pem"))


def test_cert_file_not_validated_when_shared_verify_disabled(tmp_path: Path) -> None:
    """An unavailable CA is accepted when verification is disabled at any level.

    Shared defaults are unknown at agent-model validation time, so the check
    runs on the effective merged value instead.
    """
    config = HttpApiAgentConfig(ssl_cert_file=str(tmp_path / "missing.pem"))
    assert config.ssl_cert_file is not None

    agents = AgentsConfig(
        default=AgentDefaultConfig(
            agent=["ols-chat"],
            agent_config={"ssl_verify": False},
        ),
        agents={
            "ols-chat": HttpApiAgentConfig(ssl_cert_file=str(tmp_path / "missing.pem"))
        },
    )
    _, resolved = agents.resolve_agent_config()
    assert resolved["ssl_verify"] is False


def test_ssl_verify_defaults_to_enabled(mocker: MockerFixture) -> None:
    """API verification is on by default, unlike the old hardcoded verify=False."""
    http = mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
    APIClient(APIConfig(cache_enabled=False))
    assert http.call_args.kwargs["verify"] is True
