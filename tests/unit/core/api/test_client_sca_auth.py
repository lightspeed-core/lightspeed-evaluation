"""Unit tests for SCA client authentication behavior."""

import os

from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api.client import APIClient
from lightspeed_evaluation.core.api.sca_parser import SCAStreamResult
from lightspeed_evaluation.core.models import APIConfig


def _sca_config() -> APIConfig:
    """Build a minimal SCA API configuration."""
    return APIConfig(
        enabled=True,
        api_base="https://sca.example",
        version="v1",
        endpoint_type="sca_stream",
        cache_enabled=False,
    )


def test_sca_setup_keeps_static_api_key_fallback(mocker: MockerFixture) -> None:
    """Keep existing API_KEY authentication when refresh auth is disabled."""
    mocker.patch.dict(os.environ, {"API_KEY": "static-token"}, clear=True)
    mock_client = mocker.Mock(headers={})
    mocker.patch(
        "lightspeed_evaluation.core.api.client.httpx.Client",
        return_value=mock_client,
    )

    APIClient(_sca_config())

    assert mock_client.headers["Authorization"] == "Bearer static-token"


def test_sca_refresh_auth_does_not_replace_other_endpoint_auth(
    basic_api_config_streaming_endpoint: APIConfig,
    mocker: MockerFixture,
) -> None:
    """Limit refresh authentication to the SCA endpoint type."""
    mocker.patch.dict(
        os.environ,
        {
            "API_KEY": "static-token",
            "SSO_REFRESH_TOKEN": "refresh-secret",
        },
        clear=True,
    )
    mock_client = mocker.Mock(headers={})
    mocker.patch(
        "lightspeed_evaluation.core.api.client.httpx.Client",
        return_value=mock_client,
    )

    APIClient(basic_api_config_streaming_endpoint)

    assert mock_client.headers["Authorization"] == "Bearer static-token"


def test_sca_refresh_auth_uses_generic_environment_names(
    mocker: MockerFixture,
) -> None:
    """Configure managed authentication through generic SSO variables."""
    mocker.patch.dict(
        os.environ,
        {
            "SSO_TOKEN_URL": "https://sso.example/token",
            "SSO_CLIENT_ID": "generic-client",
            "SSO_REFRESH_TOKEN": "generic-refresh-token",
        },
        clear=True,
    )
    manager_factory = mocker.patch(
        "lightspeed_evaluation.core.api.client.TokenManager.from_environment",
        return_value=None,
    )
    mocker.patch(
        "lightspeed_evaluation.core.api.client.httpx.Client",
        return_value=mocker.Mock(headers={}),
    )

    APIClient(_sca_config())

    manager_factory.assert_called_once_with(
        token_url_env="SSO_TOKEN_URL",
        client_id_env="SSO_CLIENT_ID",
        refresh_token_env="SSO_REFRESH_TOKEN",
    )


def test_sca_uses_current_token_for_chat_and_trace(mocker: MockerFixture) -> None:
    """Use the token manager for each SCA chat and trace request."""
    token_manager = mocker.Mock()
    token_manager.get_token.return_value = "current-token"
    mocker.patch(
        "lightspeed_evaluation.core.api.client.TokenManager.from_environment",
        return_value=token_manager,
    )

    success = mocker.Mock(
        status_code=200,
        headers={"content-type": "text/event-stream"},
    )
    success_context = mocker.MagicMock()
    success_context.__enter__.return_value = success

    mock_client = mocker.Mock(headers={})
    mock_client.stream.return_value = success_context
    trace_response = mocker.Mock(status_code=200)
    trace_response.json.return_value = {"observations": []}
    mock_client.get.return_value = trace_response
    mocker.patch(
        "lightspeed_evaluation.core.api.client.httpx.Client",
        return_value=mock_client,
    )
    mocker.patch(
        "lightspeed_evaluation.core.api.client.read_sca_stream",
        return_value=SCAStreamResult(
            text="SCA response", conversation_id="conversation-1"
        ),
    )
    client = APIClient(_sca_config())

    result = client.query("question")

    assert result.response == "SCA response"
    assert mock_client.stream.call_args.kwargs["headers"]["Authorization"] == (
        "Bearer current-token"
    )
    assert mock_client.get.call_args.kwargs["headers"]["Authorization"] == (
        "Bearer current-token"
    )
