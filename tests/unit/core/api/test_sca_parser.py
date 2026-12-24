"""Unit tests for SCA context extraction in sca_parser."""

from typing import Any, Optional

import pytest

from lightspeed_evaluation.core.api.sca_parser import (
    SCAStreamResult,
    extract_kb_article_contexts,
    has_kb_search,
    has_missing_sca_evidence,
    resolve_sca_contexts,
)
from lightspeed_evaluation.core.models import APIResponse

ARTICLE_1 = (
    "1. [How to configure CUPS](https://access.redhat.com/kb/388373)\n"
    "Configure CUPS with the smb backend."
)
ARTICLE_2 = (
    "2. [IPP printing fails](https://access.redhat.com/kb/1391733)\n"
    "Use IPP Everywhere drivers."
)
SEARCH_OUTPUT = f"Found 2 relevant article(s):\n\n{ARTICLE_1}\n\n{ARTICLE_2}"


def _kb_call(
    content: Any = None, citation_urls: Optional[list[str]] = None
) -> dict[str, Any]:
    """Build a search_knowledge_base tool call with a trace-style result.

    ``citation_urls`` adds the structured citation_sources list that real SCA
    search results carry alongside the formatted text.
    """
    call: dict[str, Any] = {"tool_name": "search_knowledge_base", "arguments": {}}
    if content is not None:
        update: dict[str, Any] = {"messages": [{"content": content}]}
        if citation_urls is not None:
            update["troubleshoot"] = {
                "citation_sources": [
                    {"title": f"Title {i}", "source_url": url, "score": 1.0}
                    for i, url in enumerate(citation_urls)
                ]
            }
        call["result"] = {"graph": None, "update": update}
    return call


class TestExtractKbArticleContexts:
    """Tests for extract_kb_article_contexts."""

    def test_splits_one_context_per_article(self) -> None:
        """Each numbered article becomes its own context, preamble dropped."""
        contexts = extract_kb_article_contexts([[_kb_call(SEARCH_OUTPUT)]])

        assert contexts == [ARTICLE_1, ARTICLE_2]

    def test_deduplicates_articles_across_searches_by_url(self) -> None:
        """An article returned by two searches is kept once."""
        second = f"Found 1 relevant article(s):\n\n{ARTICLE_1.replace('1.', '3.', 1)}"

        contexts = extract_kb_article_contexts(
            [[_kb_call(SEARCH_OUTPUT)], [_kb_call(second)]]
        )

        assert contexts == [ARTICLE_1, ARTICLE_2]

    def test_ignores_non_article_output_and_other_tools(self) -> None:
        """Search-limit messages and other tools' results are ignored."""
        limit_msg = "Search limit reached for this turn."
        other_tool = {"tool_name": "hydra_pcm_agent", "result": SEARCH_OUTPUT}

        contexts = extract_kb_article_contexts([[_kb_call(limit_msg)], [other_tool]])

        assert not contexts

    def test_accepts_plain_string_result(self) -> None:
        """A raw string result is parsed the same way as trace messages."""
        call = {"tool_name": "search_knowledge_base", "result": SEARCH_OUTPUT}

        assert extract_kb_article_contexts([[call]]) == [ARTICLE_1, ARTICLE_2]

    @pytest.mark.parametrize("result", [None, {}, {"update": "x"}, 42])
    def test_malformed_results_yield_nothing(self, result: Any) -> None:
        """Unexpected result shapes do not raise."""
        call = {"tool_name": "search_knowledge_base", "result": result}

        assert not extract_kb_article_contexts([[call]])

    def test_titles_containing_brackets(self) -> None:
        """Real KB titles with brackets are parsed, with and without citations."""
        first = (
            "1. [[Satellite 6] Enabling repository gives error : CDN loading "
            "error: access forbidden](https://access.redhat.com/kb/3006401)\n"
            "Repository sync fails."
        )
        second = (
            "2. ['VMWare High Availability [VMHA]' 'VM monitoring' rebooted the "
            "VM](https://access.redhat.com/kb/5384431)\nVM monitoring reboots."
        )
        output = f"Found 2 relevant article(s):\n\n{first}\n\n{second}"
        urls = [
            "https://access.redhat.com/kb/3006401",
            "https://access.redhat.com/kb/5384431",
        ]

        assert extract_kb_article_contexts([[_kb_call(output)]]) == [first, second]
        assert extract_kb_article_contexts([[_kb_call(output, urls)]]) == [
            first,
            second,
        ]

    def test_numbered_link_in_body_does_not_split_with_citations(self) -> None:
        """With citation_sources, a numbered link inside an article stays in it."""
        body_step = "1. [Download the fix](https://access.redhat.com/downloads)"
        article = f"{ARTICLE_1}\nSteps:\n{body_step}"
        output = f"Found 2 relevant article(s):\n\n{article}\n\n{ARTICLE_2}"
        urls = [
            "https://access.redhat.com/kb/388373",
            "https://access.redhat.com/kb/1391733",
        ]

        contexts = extract_kb_article_contexts([[_kb_call(output, urls)]])

        assert contexts == [article, ARTICLE_2]

    def test_declined_search_yields_nothing_without_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A declined (redundant) search returns no contexts and no format warning."""
        declined = (
            "This query is too similar to the previous search and would return "
            "redundant results. Answer the user using the knowledge base "
            "articles already retrieved."
        )

        assert not extract_kb_article_contexts([[_kb_call(declined)]])
        assert "format may have changed" not in caplog.text

    def test_warns_when_parsed_count_disagrees(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A mismatch with 'Found N' or citation_sources is logged."""
        output = f"Found 3 relevant article(s):\n\n{ARTICLE_1}\n\n{ARTICLE_2}"

        contexts = extract_kb_article_contexts([[_kb_call(output)]])

        assert contexts == [ARTICLE_1, ARTICLE_2]
        assert "declares 3 article(s) but 2 were parsed" in caplog.text

    def test_no_warning_when_counts_agree(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Consistent output does not log a format warning."""
        urls = [
            "https://access.redhat.com/kb/388373",
            "https://access.redhat.com/kb/1391733",
        ]

        extract_kb_article_contexts([[_kb_call(SEARCH_OUTPUT, urls)]])

        assert "format may have changed" not in caplog.text


class TestResolveScaContexts:
    """Tests for resolve_sca_contexts priority and guard behaviour."""

    def test_prefers_article_text_over_citation_urls(self) -> None:
        """Article text wins when the trace provided search results."""
        stream = SCAStreamResult(
            tool_calls=[[_kb_call(SEARCH_OUTPUT)]],
            chat_widgets={"citations": [{"view_uri": "https://example.com/kb/1"}]},
        )

        assert resolve_sca_contexts(stream, "conv-1") == [ARTICLE_1, ARTICLE_2]

    def test_search_without_text_returns_empty_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Search ran but trace text is missing: no URL fallback, warning logged."""
        stream = SCAStreamResult(
            tool_calls=[[_kb_call()]],
            chat_widgets={"citations": [{"view_uri": "https://example.com/kb/1"}]},
        )

        assert not resolve_sca_contexts(stream, "conv-1")
        assert "no article text is available" in caplog.text
        assert "conv-1" in caplog.text

    def test_no_search_falls_back_to_citation_urls(self) -> None:
        """Without a knowledge-base search, citation URLs are still used."""
        stream = SCAStreamResult(
            tool_calls=[[{"tool_name": "get_case_details", "arguments": {}}]],
            chat_widgets={"citations": [{"view_uri": "https://example.com/kb/1"}]},
        )

        assert resolve_sca_contexts(stream, "conv-1") == ["https://example.com/kb/1"]


def test_has_kb_search() -> None:
    """has_kb_search detects search_knowledge_base anywhere in the sequences."""
    assert has_kb_search([[{"tool_name": "x"}], [_kb_call()]])
    assert not has_kb_search([[{"tool_name": "x"}]])
    assert not has_kb_search([])


class TestHasMissingScaEvidence:
    """Tests for has_missing_sca_evidence (cache eligibility)."""

    @staticmethod
    def _response(tool_calls: list[list[dict[str, Any]]], **kwargs: Any) -> APIResponse:
        """Build an API response with the given tool calls."""
        return APIResponse(
            response="answer", conversation_id="conv-1", tool_calls=tool_calls, **kwargs
        )

    def test_search_without_result_is_missing(self) -> None:
        """A search the trace API returned nothing for is missing evidence."""
        response = self._response([[_kb_call()]], contexts_authoritative=True)

        assert has_missing_sca_evidence(response)

    def test_partial_results_are_missing(self) -> None:
        """One resolved and one unresolved search is still missing evidence."""
        response = self._response(
            [[_kb_call(SEARCH_OUTPUT)], [_kb_call()]], contexts_authoritative=True
        )

        assert has_missing_sca_evidence(response)

    def test_resolved_searches_are_complete(self) -> None:
        """Every search with a result (or no search) is complete."""
        resolved = self._response(
            [[_kb_call(SEARCH_OUTPUT)]], contexts_authoritative=True
        )
        no_search = self._response(
            [[{"tool_name": "get_case_details"}]], contexts_authoritative=True
        )

        assert not has_missing_sca_evidence(resolved)
        assert not has_missing_sca_evidence(no_search)

    def test_non_sca_responses_are_never_missing(self) -> None:
        """Responses from other endpoints (not authoritative) are unaffected."""
        response = self._response([[_kb_call()]])

        assert not has_missing_sca_evidence(response)
