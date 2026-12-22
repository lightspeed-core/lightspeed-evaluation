"""Tests for the API client disk cache using JSONDisk serialization."""

# pylint: disable=protected-access

import sqlite3
import zlib
from pathlib import Path

from diskcache import JSONDisk
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.api.client import APIClient
from lightspeed_evaluation.core.models import APIConfig, APIResponse


class TestAPIClientCacheSerialization:
    """Cache must store JSON entries and never unpickle stored values."""

    def test_initialization_uses_json_disk(
        self,
        basic_api_config_streaming_endpoint: APIConfig,
        tmp_path: Path,
        mocker: MockerFixture,
    ) -> None:
        """Client cache must be configured with JSONDisk, not default pickle."""
        basic_api_config_streaming_endpoint.cache_enabled = True
        basic_api_config_streaming_endpoint.cache_dir = str(tmp_path / "test_cache")

        mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")
        mock_cache = mocker.patch("lightspeed_evaluation.core.api.client.Cache")

        APIClient(basic_api_config_streaming_endpoint)

        mock_cache.assert_called_once_with(
            str(tmp_path / "test_cache"),
            disk=JSONDisk,
        )

    def test_cache_round_trip_stores_json_not_pickle(
        self,
        basic_api_config_query_endpoint: APIConfig,
        tmp_path: Path,
        mocker: MockerFixture,
    ) -> None:
        """Cached responses must round-trip through JSONDisk without pickle."""
        basic_api_config_query_endpoint.cache_enabled = True
        basic_api_config_query_endpoint.cache_dir = str(tmp_path / "cache")

        mocker.patch("lightspeed_evaluation.core.api.client.httpx.Client")

        client = APIClient(basic_api_config_query_endpoint)
        request = client._prepare_request("Test query")
        response = APIResponse(
            response="Cached response",
            conversation_id="conv_123",
            input_tokens=50,
            output_tokens=100,
            tool_calls=[[{"name": "tool", "arguments": {}}]],
            contexts=["ctx"],
        )

        client._add_response_to_cache(request, response)

        # Stored entries must be JSON in the SQLite cache, not pickle blobs
        db = next((tmp_path / "cache").rglob("cache.db"))
        with sqlite3.connect(db) as conn:
            values = [
                zlib.decompress(row[0])
                for row in conn.execute("SELECT value FROM Cache").fetchall()
            ]
        assert values, "expected a cache entry"
        raw = b"".join(values)
        assert b"conversation_id" in raw
        assert b"conv_123" in raw
        assert b"\x80\x04" not in raw  # pickle protocol 2+ magic bytes

        # Read back through the client and validate the model round-trip
        cached = client._get_cached_response(request)
        assert cached is not None
        assert cached.response == "Cached response"
        assert cached.conversation_id == "conv_123"
        assert cached.input_tokens == 0
        assert cached.output_tokens == 0
        assert cached.tool_calls == response.tool_calls
        assert cached.contexts == response.contexts
