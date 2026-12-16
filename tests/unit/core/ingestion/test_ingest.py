"""Tests for ingestion config loading and the ingest orchestration."""

import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.ingestion import (
    fetch_file,
    ingest,
    load_ingest_config,
)
from lightspeed_evaluation.core.ingestion.config import SourceConfig
from lightspeed_evaluation.core.ingestion.langfuse_ingest import (
    _backfill_session_ids,
    _build_langfuse_client,
    _get_session_id_from_trace,
    _split_types,
    _WindowProgress,
    fetch_api,
    traces_from_observations,
)
from lightspeed_evaluation.core.models.trace_config import LangfuseTraceSourceConfig


def _api_source(host: str | None = None) -> LangfuseTraceSourceConfig:
    """Build the shared Langfuse connection config, optionally with a host."""
    return LangfuseTraceSourceConfig(host=host)


def _write_config(path: Path, export_path: Path) -> None:
    path.write_text(textwrap.dedent(f"""
            source:
              type: file
              path: {export_path}
            turn:
              root_observation: LangGraph
            signals:
              exit_reason:
                query: "observations[?name=='supervisor'].output.intent.exit_reason | [-1]"
                values:
                  resolved: {{polarity: positive, type: inferred}}
            """))


def _export_rows() -> list:
    """Two observations for one trace: a LangGraph root and a supervisor."""
    msgs = [
        {"type": "human", "content": "pods crashlooping"},
        {"type": "ai", "content": "restart it"},
    ]
    return [
        {
            "traceId": "tr1",
            "sessionId": "s1",
            "name": "LangGraph",
            "type": "CHAIN",
            "startTime": "1",
            "output": json.dumps({"messages": msgs}),  # JSON string, as exported
        },
        {
            "traceId": "tr1",
            "sessionId": "s1",
            "name": "supervisor",
            "type": "CHAIN",
            "startTime": "2",
            "output": json.dumps({"intent": {"exit_reason": "resolved"}}),
        },
    ]


def test_load_ingest_config_parses_source_and_signals(tmp_path: Path) -> None:
    """A valid config loads into typed models."""
    export = tmp_path / "export.json"
    export.write_text("[]")
    cfg = tmp_path / "ingest.yaml"
    _write_config(cfg, export)
    config = load_ingest_config(str(cfg))
    assert config.source.type == "file"
    assert set(config.signals) == {"exit_reason"}


def test_file_source_requires_path(tmp_path: Path) -> None:
    """A file source without a path is rejected."""
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("source: {type: file}\nsignals: {s: {query: 'x'}}\n")
    with pytest.raises(ValueError):
        load_ingest_config(str(cfg))


def test_source_type_must_be_valid(tmp_path: Path) -> None:
    """An unknown source type is rejected."""
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("source: {type: ftp}\nsignals: {s: {query: 'x'}}\n")
    with pytest.raises(ValueError):
        load_ingest_config(str(cfg))


def test_api_source_loads_without_host(tmp_path: Path) -> None:
    """An api source needs no host at config load (resolved later from env)."""
    cfg = tmp_path / "ok.yaml"
    cfg.write_text("source: {type: api}\nsignals: {s: {query: 'x'}}\n")
    config = load_ingest_config(str(cfg))
    assert config.source.type == "api"


def test_api_source_rejects_connection_settings(tmp_path: Path) -> None:
    """Connection settings live only in the shared Langfuse convention."""
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "source: {type: api, host: 'https://x'}\nsignals: {s: {query: 'x'}}\n"
    )
    with pytest.raises(ValueError):
        load_ingest_config(str(cfg))


_INGEST = "lightspeed_evaluation.core.ingestion.langfuse_ingest"


def _fake_langfuse(mocker: MockerFixture) -> Any:
    """Stub the lazy langfuse import so tests run without the langfuse extra."""
    mocker.patch(f"{_INGEST}.importlib.util.find_spec", return_value=object())
    fake_langfuse = mocker.MagicMock()
    mocker.patch(
        f"{_INGEST}.importlib.import_module",
        return_value=mocker.MagicMock(Langfuse=fake_langfuse),
    )
    return fake_langfuse


def test_build_client_uses_config_host(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """An explicit source.host wins and credentials come from env."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pub")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sec")
    fake = _fake_langfuse(mocker)
    _build_langfuse_client(_api_source("https://lf.example.com"))
    fake.assert_called_once_with(
        base_url="https://lf.example.com", public_key="pub", secret_key="sec"
    )


def test_build_client_falls_back_to_env_host(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """With no source.host, LANGFUSE_HOST is used."""
    monkeypatch.setenv("LANGFUSE_HOST", "https://env.example.com")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pub")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sec")
    fake = _fake_langfuse(mocker)
    _build_langfuse_client(_api_source())
    assert fake.call_args.kwargs["base_url"] == "https://env.example.com"


def test_build_client_cleans_host(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Stray non-URL characters in the host are stripped before use."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pub")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sec")
    fake = _fake_langfuse(mocker)
    _build_langfuse_client(_api_source("https://lf.example.com/ø"))
    assert fake.call_args.kwargs["base_url"] == "https://lf.example.com"


def test_build_client_requires_a_host(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """With neither source.host nor LANGFUSE_HOST, resolution fails clearly."""
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pub")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sec")
    _fake_langfuse(mocker)
    with pytest.raises(ValueError, match="host is not set"):
        _build_langfuse_client(_api_source())


def test_fetch_file_parses_io_json_strings(tmp_path: Path) -> None:
    """Exported output/input JSON strings are parsed into objects."""
    export = tmp_path / "export.json"
    export.write_text(json.dumps(_export_rows()))
    obs = fetch_file(SourceConfig(type="file", path=str(export)))
    assert isinstance(obs[0]["output"], dict)
    assert obs[0]["output"]["messages"][0]["content"] == "pods crashlooping"


def test_fetch_file_reads_csv(tmp_path: Path) -> None:
    """A .csv export is read into observation rows."""
    export = tmp_path / "export.csv"
    export.write_text(
        "traceId,sessionId,name,type,startTime,output\n"
        'tr1,s1,supervisor,CHAIN,1,"{""intent"": {""exit_reason"": ""resolved""}}"\n'
    )
    obs = fetch_file(SourceConfig(type="file", path=str(export)))
    assert obs[0]["output"]["intent"]["exit_reason"] == "resolved"


def test_ingest_file_source_end_to_end(tmp_path: Path) -> None:
    """ingest() reads a file export and writes eval-data with signals."""
    export = tmp_path / "export.json"
    export.write_text(json.dumps(_export_rows()))
    cfg = tmp_path / "ingest.yaml"
    _write_config(cfg, export)
    out = tmp_path / "eval_data.yaml"

    summary = ingest(str(cfg), str(out))

    assert summary["conversations"] == 1
    assert summary["turns"] == 1
    data = yaml.safe_load(out.read_text())
    turn = data[0]["turns"][0]
    assert turn["query"] == "pods crashlooping"
    assert turn["response"] == "restart it"
    assert turn["signals"]["exit_reason"] == {
        "value": "resolved",
        "polarity": "positive",
        "type": "inferred",
    }


def test_split_types_single_and_multi() -> None:
    """Comma-separated observation types split into individual enum values."""
    assert _split_types(None) == [None]
    assert _split_types("") == [None]
    assert _split_types("CHAIN") == ["CHAIN"]
    assert _split_types("SPAN, CHAIN") == ["SPAN", "CHAIN"]


def test_query_limit_is_not_supported(tmp_path: Path) -> None:
    """There is no observation cap that could silently truncate traces."""
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "source: {type: api, query: {limit: 10}}\nsignals: {s: {query: 'x'}}\n"
    )
    with pytest.raises(ValueError):
        load_ingest_config(str(cfg))


def test_fetch_api_fetches_every_observation_name(mocker: MockerFixture) -> None:
    """Each configured name is paged to completion; none is starved."""

    def page(name: str) -> Any:
        row = mocker.MagicMock()
        row.json.return_value = json.dumps({"id": name, "name": name})
        return mocker.MagicMock(data=[row], meta=mocker.MagicMock(cursor=None))

    client = mocker.MagicMock()
    client.api.observations.get_many.side_effect = lambda **kw: page(kw["name"])
    source = SourceConfig.model_validate(
        {"type": "api", "query": {"observation_names": ["LangGraph", "supervisor"]}}
    )
    rows = fetch_api(client, source)
    assert [r["name"] for r in rows] == ["LangGraph", "supervisor"]


def test_traces_sort_by_instant_not_string() -> None:
    """Mixed timestamp formats order by instant (``Z`` vs fractional seconds)."""
    obs = [
        {
            "id": "late",
            "traceId": "t",
            "name": "b",
            "startTime": "2026-09-01T10:00:00Z",
        },
        {
            "id": "early",
            "traceId": "t",
            "name": "a",
            "startTime": "2026-09-01 09:59:59.500000",
        },
    ]
    trace = traces_from_observations(obs)[0]
    assert [s.span_id for s in trace.spans] == ["early", "late"]


def _dt(value: str) -> Any:
    """Parse an ISO timestamp for progress tests."""
    return datetime.fromisoformat(value)


def test_window_progress_newest_first() -> None:
    """Newest-first pages progress as the oldest seen time moves toward `since`."""
    progress = _WindowProgress(
        "LangGraph", {"since": "2026-09-01T00:00:00Z", "until": "2026-09-11T00:00:00Z"}
    )
    page = [_dt("2026-09-10T00:00:00+00:00"), _dt("2026-09-06T00:00:00+00:00")]
    assert progress.percent(page) == pytest.approx(50.0)
    progress.close()


def test_window_progress_oldest_first() -> None:
    """Oldest-first pages progress as the newest seen time moves toward `until`."""
    progress = _WindowProgress(
        "LangGraph", {"since": "2026-09-01T00:00:00Z", "until": "2026-09-11T00:00:00Z"}
    )
    page = [_dt("2026-09-01T00:00:00+00:00"), _dt("2026-09-03T12:00:00+00:00")]
    assert progress.percent(page) == pytest.approx(25.0)
    progress.close()


def test_window_progress_without_window_counts() -> None:
    """Without a window the bar only counts observations."""
    progress = _WindowProgress("LangGraph", {})
    progress.update([{"startTime": "2026-09-01T00:00:00Z"}, {}])
    assert progress.percent([_dt("2026-09-01T00:00:00+00:00")]) == 0.0
    assert progress.close() == 2


def test_backfill_session_ids_skips_already_present(mocker: MockerFixture) -> None:
    """Observations with sessionId are left alone; trace.get() is not called."""
    client = mocker.MagicMock()
    observations = [
        {"id": "1", "traceId": "t1", "sessionId": "s1"},
        {"id": "2", "traceId": "t1", "sessionId": "s1"},
    ]
    _backfill_session_ids(client, observations)
    client.api.trace.get.assert_not_called()


def test_backfill_session_ids_uses_trace_get_when_available(
    mocker: MockerFixture,
) -> None:
    """When trace.get() succeeds, it populates sessionId without fallback."""
    client = mocker.MagicMock()
    trace = mocker.MagicMock()
    trace.session_id = "s1"
    client.api.trace.get.return_value = trace

    observations = [
        {"id": "1", "traceId": "t1"},
        {"id": "2", "traceId": "t1"},
    ]
    _backfill_session_ids(client, observations)

    client.api.trace.get.assert_called_once_with("t1")
    client.api.observations.get_many.assert_not_called()
    assert observations[0]["sessionId"] == "s1"
    assert observations[1]["sessionId"] == "s1"


def test_backfill_session_ids_falls_back_to_observations(
    mocker: MockerFixture,
) -> None:
    """When trace.get() fails, falls back to observations.get_many()."""
    client = mocker.MagicMock()
    client.api.trace.get.side_effect = Exception("Endpoint removed")

    obs_data = mocker.MagicMock()
    obs_data.json.return_value = json.dumps({"id": "o1", "session_id": "s1"})
    resp = mocker.MagicMock()
    resp.data = [obs_data]
    client.api.observations.get_many.return_value = resp

    observations = [
        {"id": "1", "traceId": "t1"},
        {"id": "2", "traceId": "t1"},
    ]
    _backfill_session_ids(client, observations)

    client.api.trace.get.assert_called_once_with("t1")
    client.api.observations.get_many.assert_called_once_with(
        trace_id="t1", fields="core", limit=1
    )
    assert observations[0]["sessionId"] == "s1"
    assert observations[1]["sessionId"] == "s1"


def test_backfill_session_ids_logs_when_both_methods_fail(
    mocker: MockerFixture,
) -> None:
    """When both trace.get() and observations.get_many() fail, log and continue."""
    client = mocker.MagicMock()
    client.api.trace.get.side_effect = Exception("trace.get failed")
    client.api.observations.get_many.side_effect = Exception(
        "observations.get_many failed"
    )
    mock_logger = mocker.patch(
        "lightspeed_evaluation.core.ingestion.langfuse_ingest.logger"
    )

    observations = [{"id": "1", "traceId": "t1"}]
    _backfill_session_ids(client, observations)

    assert "sessionId" not in observations[0]
    mock_logger.warning.assert_called_once()
    assert "t1" in str(mock_logger.warning.call_args)


def test_get_session_id_from_trace_prefers_trace_get(mocker: MockerFixture) -> None:
    """_get_session_id_from_trace returns sessionId from trace.get() when available."""
    client = mocker.MagicMock()
    trace = mocker.MagicMock()
    trace.session_id = "s1"
    client.api.trace.get.return_value = trace

    result = _get_session_id_from_trace(client, "t1")

    assert result == "s1"
    client.api.trace.get.assert_called_once_with("t1")
    client.api.observations.get_many.assert_not_called()


def test_get_session_id_from_trace_falls_back_to_observations(
    mocker: MockerFixture,
) -> None:
    """_get_session_id_from_trace falls back to observations when trace.get() fails."""
    client = mocker.MagicMock()
    client.api.trace.get.side_effect = Exception("404")

    obs_data = mocker.MagicMock()
    obs_data.json.return_value = json.dumps({"sessionId": "s2"})
    resp = mocker.MagicMock()
    resp.data = [obs_data]
    client.api.observations.get_many.return_value = resp

    result = _get_session_id_from_trace(client, "t1")

    assert result == "s2"
    client.api.observations.get_many.assert_called_once()


def test_get_session_id_from_trace_returns_none_when_all_fail(
    mocker: MockerFixture,
) -> None:
    """_get_session_id_from_trace returns None when both methods fail."""
    client = mocker.MagicMock()
    client.api.trace.get.side_effect = Exception("trace failed")
    client.api.observations.get_many.side_effect = Exception("observations failed")

    result = _get_session_id_from_trace(client, "t1")

    assert result is None
