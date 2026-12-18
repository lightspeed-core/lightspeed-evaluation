"""Exercise the OLS approval handshake over real loopback HTTP connections."""

import json
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from socketserver import ThreadingMixIn
from threading import Event, Thread
from typing import Any
from uuid import uuid4
from wsgiref.simple_server import WSGIServer, make_server
from wsgiref.types import StartResponse, WSGIEnvironment

import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.models import SystemConfig, TurnData
from lightspeed_evaluation.pipeline.behavioral.models import RunContext
from lightspeed_evaluation.pipeline.behavioral.orchestrator import (
    _build_run_contexts,
    _clone_config_for_run,
)
from lightspeed_evaluation.pipeline.evaluation.driver import HttpApiDriver


class ConcurrentWSGIServer(ThreadingMixIn, WSGIServer):
    """Accept approval POSTs while streaming requests are waiting."""

    daemon_threads = True


def event(name: str, data: dict[str, Any]) -> bytes:
    """Encode one OLS JSON SSE event."""
    return ("data: " + json.dumps({"event": name, "data": data}) + "\n\n").encode()


@pytest.fixture(name="ols_server")
def fixture_ols_server() -> Iterator[tuple[str, list[str]]]:
    """Serve OLS-shaped SSE, pausing each tool until its decision POST arrives."""
    pending: dict[str, Event] = {}
    requests: list[str] = []

    def application(
        environ: WSGIEnvironment, start_response: StartResponse
    ) -> Iterator[bytes]:
        path = environ["PATH_INFO"]
        requests.append(path)
        data = json.loads(environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"])))
        headers = [("Content-Type", "application/json")]
        if environ.get("HTTP_AUTHORIZATION") != "Bearer test-user":
            start_response("401 Unauthorized", headers)
            yield b"null"
            return
        if path == "/v1/tool-approvals/decision":
            decision = pending.get(data.get("approval_id"))
            if decision is None or data.get("approved") is not True:
                start_response("404 Not Found", headers)
            else:
                start_response("200 OK", headers)
                decision.set()
            yield b"null"
            return
        assert path == "/v1/streaming_query"
        if data.get("media_type", "text/plain") != "application/json":
            start_response("200 OK", [("Content-Type", "text/plain")])
            yield b"Approval request: {}\n"
            return
        start_response("200 OK", headers)
        conversation_id = str(uuid4())
        yield event("start", {"conversation_id": conversation_id})
        for index in range(2):
            tool_id = f"{conversation_id}-{index}"
            decision = Event()
            pending[tool_id] = decision
            yield event(
                "tool_call",
                {"id": tool_id, "name": "resources_create_or_update", "args": {}},
            )
            yield event(
                "approval_required",
                {
                    "approval_id": tool_id,
                    "tool_name": "resources_create_or_update",
                    "tool_args": {},
                    "tool_annotation": {"readOnlyHint": False},
                },
            )
            if not decision.wait(timeout=3):
                yield event("error", {"token": "Approval was not received"})
                return
            yield event("tool_result", {"id": tool_id, "content": "created"})
        yield event("token", {"token": "Done"})
        yield event("end", {"input_tokens": 10, "output_tokens": 1})

    with make_server(
        "127.0.0.1", 0, application, server_class=ConcurrentWSGIServer
    ) as server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            for decision in list(pending.values()):
                decision.set()
            server.shutdown()
            thread.join(timeout=5)


def execute_context(context: RunContext) -> TurnData:
    """Follow the worker-to-driver path without invoking a judge or a cluster."""
    config = SystemConfig.model_validate(
        _clone_config_for_run(
            context.config_dict,
            context.agent_name,
            context.run_index > 1,
            context.run_output_dir,
        )
    )
    assert config.agents is not None
    _, effective = config.agents.resolve_agent_config(context.agent_name)
    driver = HttpApiDriver(effective)
    turn = TurnData(turn_id="investigate", query="Investigate")
    try:
        error, conversation_id = driver.execute_turn(turn)
    finally:
        driver.close()
    assert error is None, error
    assert conversation_id
    assert turn.response == "Done"
    tool_calls = turn.model_dump()["tool_calls"]
    assert len(tool_calls) == 2
    assert all(sequence[0]["result"] == "created" for sequence in tool_calls)
    return turn


@pytest.mark.parametrize("parallel", [False, True])
def test_streaming_approval_across_runs(
    ols_server: tuple[str, list[str]], parallel: bool, mocker: MockerFixture
) -> None:
    """Preserve shared approval settings and finish three gated HTTP streams."""
    url, requests = ols_server
    mocker.patch.dict("os.environ", {"API_KEY": "test-user", "NO_PROXY": "127.0.0.1"})
    config = SystemConfig.model_validate(
        {
            "agents": {
                "default": {
                    "agent": ["chat"],
                    "repeat": 3,
                    "parallel": parallel,
                    "agent_config": {"auto_approve": True, "timeout": 5},
                },
                "chat": {
                    "type": "http_api",
                    "api_base": url,
                    "endpoint_type": "streaming",
                    "cache_enabled": False,
                },
            },
        }
    )
    contexts = _build_run_contexts(
        config,
        [],
        {
            "default_agents": ["chat"],
            "run_matrix": [("chat", i) for i in range(1, 4)],
            "output_base": "unused",
            "timestamp": "unused",
        },
    )
    if parallel:
        with ProcessPoolExecutor(
            max_workers=3, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            turns = list(executor.map(execute_context, contexts))
    else:
        turns = [execute_context(context) for context in contexts]
    assert len({turn.conversation_id for turn in turns}) == 3
    assert requests.count("/v1/streaming_query") == 3
    assert requests.count("/v1/tool-approvals/decision") == 6
