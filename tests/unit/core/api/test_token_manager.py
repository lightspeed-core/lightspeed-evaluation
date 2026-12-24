"""Unit tests for refreshable OAuth authentication."""

import os

import httpx
import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api.token_manager import TokenManager
from lightspeed_evaluation.core.system.exceptions import APIError, ConfigurationError


def _token_response(mocker: MockerFixture, **payload: object) -> object:
    """Build a successful mocked token response."""
    response = mocker.Mock()
    response.json.return_value = payload
    return response


class TestTokenManager:
    """Tests for proactive token refresh behavior."""

    def test_disabled_without_refresh_token(self, mocker: MockerFixture) -> None:
        """Keep managed authentication opt-in."""
        mocker.patch.dict(os.environ, {}, clear=True)

        assert (
            TokenManager.from_environment(
                token_url_env="TOKEN_URL",
                client_id_env="CLIENT_ID",
                refresh_token_env="REFRESH_TOKEN",
            )
            is None
        )

    def test_environment_configuration(self, mocker: MockerFixture) -> None:
        """Build the manager entirely from explicit environment values."""
        mocker.patch.dict(
            os.environ,
            {
                "REFRESH_TOKEN": "refresh-secret",
                "TOKEN_URL": "https://sso.example/token",
                "CLIENT_ID": "oauth-client",
            },
            clear=True,
        )

        manager = TokenManager.from_environment(
            token_url_env="TOKEN_URL",
            client_id_env="CLIENT_ID",
            refresh_token_env="REFRESH_TOKEN",
        )

        assert manager is not None
        assert manager.token_url == "https://sso.example/token"
        assert manager.client_id == "oauth-client"
        assert manager.refresh_token == "refresh-secret"

    def test_rejects_non_https_token_url(self) -> None:
        """Reject an insecure token URL before sending refresh credentials."""
        with pytest.raises(ConfigurationError, match="Token URL must use HTTPS"):
            TokenManager(
                token_url="http://sso.example/token",
                client_id="oauth-client",
                refresh_token="refresh-secret",
            )

    @pytest.mark.parametrize("missing", ["TOKEN_URL", "CLIENT_ID"])
    def test_missing_environment_configuration(
        self, missing: str, mocker: MockerFixture
    ) -> None:
        """Reject refresh authentication with incomplete configuration."""
        environment = {
            "REFRESH_TOKEN": "refresh-secret",
            "TOKEN_URL": "https://sso.example/token",
            "CLIENT_ID": "oauth-client",
        }
        del environment[missing]
        mocker.patch.dict(os.environ, environment, clear=True)

        with pytest.raises(ConfigurationError, match=missing):
            TokenManager.from_environment(
                token_url_env="TOKEN_URL",
                client_id_env="CLIENT_ID",
                refresh_token_env="REFRESH_TOKEN",
            )

    @pytest.mark.parametrize(
        ("expires_in", "before_refresh", "after_refresh"),
        [(900, 719, 721), (600, 479, 481)],
    )
    def test_reuses_then_refreshes_token(
        self,
        expires_in: int,
        before_refresh: int,
        after_refresh: int,
        mocker: MockerFixture,
    ) -> None:
        """Refresh at eighty percent of the issuer-reported lifetime."""
        clock = mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.time.monotonic",
            return_value=0,
        )
        post = mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            side_effect=[
                _token_response(mocker, access_token="access-1", expires_in=expires_in),
                _token_response(mocker, access_token="access-2", expires_in=expires_in),
            ],
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        assert manager.get_token() == "access-1"
        clock.return_value = before_refresh
        assert manager.get_token() == "access-1"
        clock.return_value = after_refresh
        assert manager.get_token() == "access-2"
        assert post.call_count == 2

    def test_refresh_request_shape(self, mocker: MockerFixture) -> None:
        """Send the refresh-token grant as form data."""
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.time.monotonic",
            return_value=0,
        )
        post = mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            return_value=_token_response(mocker, access_token="access", expires_in=900),
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        manager.get_token()

        post.assert_called_once_with(
            "https://sso.example/token",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={
                "refresh_token": "refresh-secret",
                "client_id": "customer-portal",
                "grant_type": "refresh_token",
            },
            timeout=30,
        )

    def test_replacement_refresh_token_is_used_and_preserved(
        self, mocker: MockerFixture
    ) -> None:
        """Use a rotated refresh token and retain it when later omitted."""
        clock = mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.time.monotonic",
            return_value=0,
        )
        post = mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            side_effect=[
                _token_response(
                    mocker,
                    access_token="access-1",
                    refresh_token="rotated-secret",
                    expires_in=1,
                ),
                _token_response(mocker, access_token="access-2", expires_in=1),
            ],
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        manager.get_token()
        clock.return_value = 1
        manager.get_token()

        assert post.call_args_list[0].kwargs["data"]["refresh_token"] == (
            "refresh-secret"
        )
        assert post.call_args_list[1].kwargs["data"]["refresh_token"] == (
            "rotated-secret"
        )
        assert manager.refresh_token == "rotated-secret"

    def test_missing_access_token_fails(self, mocker: MockerFixture) -> None:
        """Reject a successful response that lacks an access token."""
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            return_value=_token_response(mocker),
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        with pytest.raises(APIError, match="does not contain access_token"):
            manager.get_token()

    @pytest.mark.parametrize("expires_in", [None, 0, -1, "900", True])
    def test_invalid_expiry_fails(
        self, expires_in: object, mocker: MockerFixture
    ) -> None:
        """Require a positive numeric issuer-reported token lifetime."""
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            return_value=_token_response(
                mocker,
                access_token="access",
                refresh_token="rotated-secret",
                expires_in=expires_in,
            ),
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        with pytest.raises(APIError, match="valid expires_in"):
            manager.get_token()

        assert manager.refresh_token == "rotated-secret"
        assert vars(manager)["_access_token"] is None

    def test_response_delay_exhausts_usable_lifetime(
        self, mocker: MockerFixture
    ) -> None:
        """Reject a token received after its conservative refresh deadline."""
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.time.monotonic",
            side_effect=[100, 149],
        )
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            return_value=_token_response(mocker, access_token="access", expires_in=60),
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        with pytest.raises(APIError, match="usable lifetime is already exhausted"):
            manager.get_token()

    def test_non_object_token_response_fails(self, mocker: MockerFixture) -> None:
        """Reject valid JSON that is not an object with a clear API error."""
        response = mocker.Mock()
        response.json.return_value = []
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            return_value=response,
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        with pytest.raises(APIError, match="not a JSON object"):
            manager.get_token()

    def test_http_failure_hides_token(self, mocker: MockerFixture) -> None:
        """Wrap token endpoint failures without including the refresh token."""
        mocker.patch(
            "lightspeed_evaluation.core.api.token_manager.httpx.post",
            side_effect=httpx.ConnectError("connection failed"),
        )
        manager = TokenManager(
            token_url="https://sso.example/token",
            client_id="customer-portal",
            refresh_token="refresh-secret",
        )

        with pytest.raises(APIError, match="Failed to refresh") as exc_info:
            manager.get_token()
        assert "refresh-secret" not in str(exc_info.value)
