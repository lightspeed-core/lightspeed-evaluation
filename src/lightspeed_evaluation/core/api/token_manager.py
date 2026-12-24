"""Refreshable OAuth bearer token management."""

import logging
import math
import os
import threading
import time
from typing import Optional
from urllib.parse import urlsplit

import httpx

from lightspeed_evaluation.core.system.exceptions import APIError, ConfigurationError

logger = logging.getLogger(__name__)


class TokenManager:
    """Obtain and proactively refresh an OAuth access token."""

    def __init__(
        self,
        token_url: str,
        client_id: str,
        refresh_token: str,
    ) -> None:
        """Initialize the manager without making a network request.

        Args:
            token_url: OpenID Connect token endpoint.
            client_id: OpenID Connect client identifier.
            refresh_token: Refresh token used to generate access tokens.
        """
        if urlsplit(token_url).scheme.lower() != "https":
            raise ConfigurationError("Token URL must use HTTPS")

        self.token_url = token_url
        self.client_id = client_id
        self.refresh_token = refresh_token
        self._access_token: Optional[str] = None
        self._refresh_at = 0.0
        self._lock = threading.Lock()

    @classmethod
    def from_environment(
        cls,
        *,
        token_url_env: str,
        client_id_env: str,
        refresh_token_env: str,
    ) -> Optional["TokenManager"]:
        """Build an enabled manager from explicitly named environment variables.

        The refresh-token variable enables managed authentication. The token URL
        and client ID variables must also be supplied when it is set.
        """
        refresh_token = os.getenv(refresh_token_env)
        if not refresh_token:
            return None

        return cls(
            token_url=_required_env(token_url_env),
            client_id=_required_env(client_id_env),
            refresh_token=refresh_token,
        )

    def get_token(self) -> str:
        """Return a usable access token, refreshing it when due."""
        if self._access_token and time.monotonic() < self._refresh_at:
            return self._access_token

        with self._lock:
            if self._access_token and time.monotonic() < self._refresh_at:
                return self._access_token
            self._refresh()
            if self._access_token is None:
                raise APIError("Token refresh returned no access token")
            return self._access_token

    def _refresh(self) -> None:
        """Generate an access token and update local token state."""
        request_started_at = time.monotonic()
        try:
            response = httpx.post(
                self.token_url,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                data={
                    "refresh_token": self.refresh_token,
                    "client_id": self.client_id,
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise APIError("Failed to refresh access token") from exc

        if not isinstance(payload, dict):
            raise APIError("Token response is not a JSON object")

        access_token = payload.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise APIError("Token response does not contain access_token")

        replacement_refresh_token = payload.get("refresh_token")
        if isinstance(replacement_refresh_token, str) and replacement_refresh_token:
            self.refresh_token = replacement_refresh_token

        expires_in = payload.get("expires_in")
        if (
            not isinstance(expires_in, (int, float))
            or isinstance(expires_in, bool)
            or not math.isfinite(expires_in)
            or expires_in <= 0
        ):
            raise APIError("Token response does not contain a valid expires_in")

        refresh_seconds = expires_in * 0.8
        refresh_at = request_started_at + refresh_seconds
        response_received_at = time.monotonic()
        if refresh_at <= response_received_at:
            raise APIError("Token response usable lifetime is already exhausted")

        self._access_token = access_token
        self._refresh_at = refresh_at
        logger.info(
            "Refreshed access token; next refresh in %.0f seconds",
            refresh_at - response_received_at,
        )


def _required_env(name: str) -> str:
    """Read a required non-empty environment variable."""
    value = os.getenv(name)
    if not value:
        raise ConfigurationError(f"Environment variable {name} is required")
    return value
