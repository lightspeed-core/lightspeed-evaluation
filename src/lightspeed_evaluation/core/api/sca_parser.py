"""SCA (Support Case Agent) SSE stream parsing and post-processing utilities."""

import json
import logging
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from lightspeed_evaluation.core.models import APIResponse
from lightspeed_evaluation.core.system.exceptions import APIError

logger = logging.getLogger(__name__)

KB_SEARCH_TOOL = "search_knowledge_base"

# SCA ingests trace observations asynchronously, so they may not be queryable the
# moment the stream ends. Delays (seconds) between re-fetches when a search ran but
# the trace API returned nothing yet. About 30s in total: ~7s was not enough under
# concurrent load (12% of turns lost contexts).
SCA_TRACE_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 15.0)

# search_knowledge_base output text looks like:
#   "Found 3 relevant article(s):\n\n"
#   "1. [Article title](https://access.redhat.com/kb/123)\n<article text>..."
# The tool result also lists the same articles as structured data in
# result.update.troubleshoot.citation_sources ({title, source_url, score, ...}),
# which is used to identify articles; the text is only split at their headers.
# Header line: number, Markdown link to the article and nothing after it. The
# title match is greedy so titles containing brackets ("[Satellite 6] ...") work.
_ARTICLE_HEADER = re.compile(
    r"^\d+\.\s+\[.*\]\((?P<url>[^)\s]+)\)[ \t]*$", re.MULTILINE
)
_FOUND_COUNT = re.compile(r"Found (\d+) relevant article", re.IGNORECASE)


@dataclass
class SCAStreamResult:
    """Aggregated data from a single SCA SSE stream."""

    text: str = ""
    conversation_id: str | None = None
    trace_id: str | None = None
    tool_calls: list[list[dict[str, Any]]] = field(default_factory=list)
    chat_widgets: dict[str, Any] = field(default_factory=dict)


def parse_sca_tool_call(data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a normalised tool-call dict from an SCA event payload."""
    tool_name = data.get("name") or data.get("tool_name") or ""
    arguments = data.get("args") or data.get("arguments") or {}
    if not tool_name:
        return None
    tool_call: dict[str, Any] = {"tool_name": tool_name, "arguments": arguments}
    result = data.get("result")
    if result is not None:
        tool_call["result"] = result
    return tool_call


def _is_tool_node(node: dict[str, Any]) -> bool:
    """Check whether a trace node represents a tool call."""
    node_type = node.get("type", "").lower()
    return node_type == "tool" or "tool" in node.get("name", "").lower()


def extract_tool_calls_from_trace(
    trace_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract tool calls from a trace object.

    Supports two schemas:
    1. New SCA schema: trace has ``event == "tool_call"`` with ``tool_name``
       directly on the trace dict.
    2. Legacy node-tree schema: trace contains a ``nodes`` list with nested
       tool entries identified by type or name.
    """
    tool_calls: list[dict[str, Any]] = []

    if trace_data.get("event") == "tool_call":
        tool_name = trace_data.get("tool_name", "")
        if tool_name:
            tool_calls.append({"tool_name": tool_name, "arguments": {}})
        return tool_calls

    nodes = trace_data.get("nodes", [])
    if not isinstance(nodes, list):
        return tool_calls

    candidates = list(_iter_tool_candidates(nodes))
    for candidate in candidates:
        tc = parse_sca_tool_call(candidate)
        if tc:
            tool_calls.append(tc)
    return tool_calls


def _iter_tool_candidates(
    nodes: list[Any],
) -> Iterator[dict[str, Any]]:
    """Yield dicts from *nodes* (and their children) that look like tool calls."""
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if _is_tool_node(node):
            yield node
        children = node.get("children") or node.get("nodes") or []
        if not isinstance(children, list):
            continue
        for child in children:
            if isinstance(child, dict) and _is_tool_node(child):
                yield child


def iter_sca_events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """Decode complete SSE frames, ignoring heartbeat comments."""
    data_lines: list[str] = []
    event_name = ""

    for line in response.iter_lines():
        if line.startswith(":"):
            continue

        if not line:
            if data_lines:
                yield _decode_sca_event(data_lines, event_name)
            data_lines = []
            event_name = ""
            continue

        sse_field, _, value = line.partition(":")
        value = value.removeprefix(" ")

        if sse_field == "data":
            data_lines.append(value)
        elif sse_field == "event":
            event_name = value


def _decode_sca_event(data_lines: list[str], event_name: str) -> dict[str, Any]:
    """Parse an event payload, using the SSE event name as a fallback."""
    try:
        event = json.loads("\n".join(data_lines))
    except json.JSONDecodeError as exc:
        raise APIError("Invalid JSON in SCA SSE event") from exc

    if not isinstance(event, dict):
        raise APIError("Expected an object in SCA SSE event")

    event["event"] = event.get("event") or event_name
    return event


def _parse_json_field(value: Any) -> Any:
    """Parse a value that may be a JSON string, returning the original on failure."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def extract_citation_contexts(chat_widgets: dict[str, Any]) -> list[str]:
    """Pull citation URLs from chat_widgets into context strings."""
    citations = chat_widgets.get("citations", [])
    if not isinstance(citations, list):
        return []
    contexts: list[str] = []
    for cite in citations:
        if isinstance(cite, dict):
            url = cite.get("view_uri", "")
            if url:
                contexts.append(url)
    return contexts


def has_kb_search(tool_calls: list[list[dict[str, Any]]]) -> bool:
    """Return True if any tool call is a search_knowledge_base call."""
    return any(
        isinstance(tc, dict) and tc.get("tool_name") == KB_SEARCH_TOOL
        for seq in tool_calls
        for tc in seq
    )


def has_missing_sca_evidence(response: APIResponse) -> bool:
    """Return True if an SCA response lacks trace results for a search.

    A search_knowledge_base call without a result means the trace API had not
    returned that search's articles, so the response's contexts are incomplete.
    Such responses should not be cached: a later run can retrieve the evidence.
    Responses from other endpoints (not contexts-authoritative) return False.
    """
    return response.contexts_authoritative and any(
        isinstance(tc, dict)
        and tc.get("tool_name") == KB_SEARCH_TOOL
        and tc.get("result") is None
        for seq in response.tool_calls
        for tc in seq
    )


def fetch_trace_observations_until_ready(
    fetch: Callable[[Optional[str], str], Optional[list[dict[str, Any]]]],
    stream_result: SCAStreamResult,
    conversation_id: str,
    follow_up_turn: bool,
) -> list[dict[str, Any]]:
    """Fetch an SCA turn's trace observations, re-fetching until they are ingested.

    Re-fetches (per ``SCA_TRACE_RETRY_DELAYS``) only while a search ran and the
    trace API returned no observations yet. A failed request is not retried.
    Without a trace_id the trace API is queried by session, which for a
    follow-up turn would include earlier turns' searches, so those observations
    are not used.

    Args:
        fetch: Performs one trace API request, called with the turn's trace_id
            and conversation ID. Returns the observations, an empty list when
            none are available yet, or None when the request failed.
        stream_result: Parsed SCA stream for the turn.
        conversation_id: Conversation ID (trace session fallback and logging).
        follow_up_turn: True if the turn continues an existing conversation.

    Returns:
        The turn's observations, or an empty list if none are available.
    """
    if follow_up_turn and not stream_result.trace_id:
        logger.warning(
            "No trace_id for follow-up turn of conversation %s; session-level "
            "trace observations would include earlier turns, so none are used",
            conversation_id,
        )
        return []

    observations = fetch(stream_result.trace_id, conversation_id)
    for attempt, delay in enumerate(SCA_TRACE_RETRY_DELAYS, start=1):
        if observations is None or observations:
            break
        if not has_kb_search(stream_result.tool_calls):
            break
        logger.info(
            "Trace observations not available yet for conversation %s; "
            "re-fetching in %.1fs (attempt %d/%d)",
            conversation_id,
            delay,
            attempt,
            len(SCA_TRACE_RETRY_DELAYS),
        )
        time.sleep(delay)
        observations = fetch(stream_result.trace_id, conversation_id)
    return observations or []


def _kb_result_texts(result: Any) -> list[str]:
    """Return the text payloads of a search_knowledge_base result."""
    if isinstance(result, str):
        return [result]
    if not isinstance(result, dict):
        return []
    update = result.get("update")
    messages = update.get("messages") if isinstance(update, dict) else None
    if not isinstance(messages, list):
        return []
    return [
        msg["content"]
        for msg in messages
        if isinstance(msg, dict) and isinstance(msg.get("content"), str)
    ]


def _citation_source_urls(result: Any) -> list[str]:
    """Return article URLs from a search result's structured citation_sources.

    Returns an empty list when the result has no citation_sources (e.g. a
    plain-string result or a declined search).
    """
    if not isinstance(result, dict):
        return []
    update = result.get("update")
    state = update.get("troubleshoot") if isinstance(update, dict) else None
    sources = state.get("citation_sources") if isinstance(state, dict) else None
    if not isinstance(sources, list):
        return []
    return [
        src["source_url"]
        for src in sources
        if isinstance(src, dict)
        and isinstance(src.get("source_url"), str)
        and src["source_url"]
    ]


def _split_articles(text: str, known_urls: list[str]) -> list[tuple[str, str]]:
    """Split search output text into ``(url, article_text)`` pairs.

    An article starts at a header line (``N. [Title](url)``) and runs until
    the next header. When ``known_urls`` (from citation_sources) is given,
    only headers linking to one of those URLs count, so numbered links inside
    an article body never start a new article. Without it, any header line
    counts. Each URL starts at most one article.
    """
    allowed = set(known_urls)
    headers: list[tuple[int, str]] = []
    for match in _ARTICLE_HEADER.finditer(text):
        url = match.group("url")
        if (allowed and url not in allowed) or any(url == u for _, u in headers):
            continue
        headers.append((match.start(), url))

    ends = [start for start, _ in headers[1:]] + [len(text)]
    return [(url, text[start:end].strip()) for (start, url), end in zip(headers, ends)]


def _warn_on_count_mismatch(
    text: str, articles: list[tuple[str, str]], known_urls: list[str]
) -> None:
    """Log a warning when parsed articles disagree with what the output declares.

    Compares against the "Found N relevant article(s)" line and the
    citation_sources list, so a change in SCA's output format is reported
    instead of silently producing fewer contexts.
    """
    found = _FOUND_COUNT.search(text)
    expected = [int(found.group(1))] if found else []
    if known_urls:
        expected.append(len(known_urls))
    if any(count != len(articles) for count in expected):
        logger.warning(
            "SCA search output declares %s article(s) but %d were parsed; "
            "the search_knowledge_base output format may have changed",
            "/".join(str(count) for count in expected),
            len(articles),
        )


def extract_kb_article_contexts(tool_calls: list[list[dict[str, Any]]]) -> list[str]:
    """Extract retrieved article text from search_knowledge_base results.

    Articles are identified by the structured ``citation_sources`` in each
    search result when present, falling back to header lines in the output
    text. Each article becomes one context string (title line with URL,
    followed by the article text). Articles returned by more than one search
    are de-duplicated by URL. Non-article output such as "Search limit
    reached" messages is ignored.

    Args:
        tool_calls: Tool call sequences, enriched with trace results.

    Returns:
        Article context strings in retrieval order; empty if none found.
    """
    contexts: list[str] = []
    seen: set[str] = set()
    for seq in tool_calls:
        for tc in seq:
            if not isinstance(tc, dict) or tc.get("tool_name") != KB_SEARCH_TOOL:
                continue
            known_urls = _citation_source_urls(tc.get("result"))
            for text in _kb_result_texts(tc.get("result")):
                articles = _split_articles(text, known_urls)
                _warn_on_count_mismatch(text, articles, known_urls)
                for url, article in articles:
                    if url not in seen:
                        seen.add(url)
                        contexts.append(article)
    return contexts


def resolve_sca_contexts(
    stream_result: SCAStreamResult, conversation_id: str
) -> list[str]:
    """Choose the contexts to report for an SCA turn.

    Priority:
    1. Article text from search_knowledge_base results (trace API).
    2. If search_knowledge_base ran but no article text is available
       (e.g. the trace API failed), return no contexts so context-based
       metrics report missing data instead of scoring against URLs.
    3. Otherwise fall back to citation URLs from chat widgets.

    Args:
        stream_result: Parsed SCA stream, already enriched from the trace API.
        conversation_id: Conversation ID, used for logging.

    Returns:
        List of context strings.
    """
    article_contexts = extract_kb_article_contexts(stream_result.tool_calls)
    if article_contexts:
        return article_contexts
    if has_kb_search(stream_result.tool_calls):
        logger.warning(
            "search_knowledge_base ran but no article text is available for "
            "conversation %s (trace API returned no results); contexts left "
            "empty so context-based metrics are not scored against citation URLs",
            conversation_id,
        )
        return []
    return extract_citation_contexts(stream_result.chat_widgets)


def enrich_from_trace(
    stream_result: SCAStreamResult,
    observations: list[dict[str, Any]],
) -> None:
    """Enrich tool calls with trace observations.

    Merges ``observations`` (from the SCA trace API) into
    ``stream_result.tool_calls`` with the actual arguments and results
    returned by the Hydra search_knowledge_base tool.

    Best-effort: callers should log and ignore failures so they never
    block the main evaluation flow.
    """
    if observations:
        logger.info(
            "Enriching tool calls with %d trace observations",
            len(observations),
        )
        merge_trace_tool_calls(stream_result, observations)
    else:
        logger.info(
            "No trace observations found",
        )


def merge_trace_tool_calls(
    stream_result: SCAStreamResult,
    observations: list[dict[str, Any]],
) -> None:
    """Merge trace observations into existing tool call sequences."""
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        tool_entry: dict[str, Any] = {
            "tool_name": obs.get("name", "search_knowledge_base"),
            "arguments": _parse_json_field(obs.get("input", "{}")),
        }
        output = obs.get("output")
        if output is not None:
            tool_entry["result"] = _parse_json_field(output)

        merged = False
        for tc_seq in stream_result.tool_calls:
            if (
                tc_seq
                and tc_seq[0].get("tool_name") == "search_knowledge_base"
                and not tc_seq[0].get("arguments")
            ):
                tc_seq[0].update(tool_entry)
                merged = True
                break
        if not merged:
            stream_result.tool_calls.append([tool_entry])


def read_sca_stream(response: httpx.Response) -> SCAStreamResult:
    """Assemble assistant tokens, tool calls, and metadata from the stream."""
    chunks: list[str] = []
    result = SCAStreamResult()

    for event in iter_sca_events(response):
        _update_metadata(result, event)
        _dispatch_event(result, event, chunks)
        _collect_trace_tool_calls(result, event)

    if not result.text and chunks:
        result.text = "".join(chunks)
    if result.text:
        return result
    raise APIError("SCA stream completed without assistant text")


def _update_metadata(result: SCAStreamResult, event: dict[str, Any]) -> None:
    """Update conversation and trace IDs from an event."""
    result.conversation_id = event.get("conversation_id") or result.conversation_id
    tid = event.get("trace_id")
    if tid:
        result.trace_id = tid


def _dispatch_event(
    result: SCAStreamResult,
    event: dict[str, Any],
    chunks: list[str],
) -> None:
    """Route an SSE event by type, updating *result* and *chunks*."""
    event_type = event["event"]

    if event_type == "error":
        raise APIError(f"SCA stream error: {event.get('data')}")

    if event_type == "token":
        token = event.get("data")
        if not isinstance(token, str):
            raise APIError("SCA token data must be a string")
        chunks.append(token)

    elif event_type == "tool_call":
        tool_data = event.get("data", event)
        if isinstance(tool_data, dict):
            tc = parse_sca_tool_call(tool_data.get("token", tool_data))
            if tc:
                result.tool_calls.append([tc])

    elif event_type == "end":
        result.text = "".join(chunks)
        widgets = event.get("chat_widgets")
        if isinstance(widgets, dict):
            result.chat_widgets = widgets


def _collect_trace_tool_calls(result: SCAStreamResult, event: dict[str, Any]) -> None:
    """Extract tool calls from the trace field."""
    trace_data = event.get("trace")
    if not isinstance(trace_data, dict):
        return
    extracted = extract_tool_calls_from_trace(trace_data)
    for tc in extracted:
        result.tool_calls.append([tc])
