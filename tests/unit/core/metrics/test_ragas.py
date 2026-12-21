"""Unit tests for RagasMetrics."""

import concurrent.futures
from typing import Any

import pytest
from pytest_mock import MockerFixture

from lightspeed_evaluation.core.embedding.manager import EmbeddingError
from lightspeed_evaluation.core.metrics.ragas import RagasMetrics
from lightspeed_evaluation.core.models import EvaluationScope, TurnData
from lightspeed_evaluation.core.system.exceptions import (
    ConfigurationError,
    EvaluationError,
)


class TestLazyEmbeddingManagerProperty:
    """Test lazy initialization of the embedding_manager property."""

    def test_initialized_on_first_access(
        self, ragas_metrics: RagasMetrics, mocker: MockerFixture
    ) -> None:
        """First property access should create and return RagasEmbeddingManager."""
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.RagasEmbeddingManager",
        )

        result = ragas_metrics.embedding_manager

        assert result is mock_cls.return_value
        mock_cls.assert_called_once()

    def test_cached_after_first_access(
        self, ragas_metrics: RagasMetrics, mocker: MockerFixture
    ) -> None:
        """Subsequent accesses should return the cached instance."""
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.RagasEmbeddingManager",
        )

        first = ragas_metrics.embedding_manager
        second = ragas_metrics.embedding_manager

        assert first is second
        mock_cls.assert_called_once()

    def test_concurrent_access_creates_single_instance(
        self, ragas_metrics: RagasMetrics, mocker: MockerFixture
    ) -> None:
        """Concurrent threads should only create one RagasEmbeddingManager."""
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.RagasEmbeddingManager",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(lambda: ragas_metrics.embedding_manager)
                for _ in range(8)
            ]
            results = [f.result() for f in futures]

        mock_cls.assert_called_once()
        assert all(r is results[0] for r in results)


class TestEvaluateExceptionHandling:
    """Test that evaluate() catches the expected exception types."""

    @pytest.mark.parametrize(
        "exception_case",
        [
            (EvaluationError, "base evaluation error"),
            (ConfigurationError, "unknown provider xyz"),
            (EmbeddingError, "unsupported embedding provider"),
            (RuntimeError, "unexpected runtime failure"),
            (ValueError, "invalid value"),
            (TypeError, "type mismatch"),
            (ImportError, "missing module"),
        ],
    )
    def test_catches_exception_gracefully(
        self,
        ragas_metrics: RagasMetrics,
        turn_scope: EvaluationScope,
        mocker: MockerFixture,
        exception_case: tuple[type, str],
    ) -> None:
        """evaluate() should return (None, error_message) for caught exceptions."""
        exception_class, exception_msg = exception_case
        ragas_metrics.supported_metrics["faithfulness"] = mocker.MagicMock(
            side_effect=exception_class(exception_msg)
        )

        score, reason = ragas_metrics.evaluate(
            "faithfulness", mocker.MagicMock(), turn_scope
        )

        assert score is None
        assert exception_msg in reason
        assert "evaluation failed" in reason

    def test_unsupported_metric_returns_none(
        self,
        ragas_metrics: RagasMetrics,
        turn_scope: EvaluationScope,
        mocker: MockerFixture,
    ) -> None:
        """Unsupported metric name should return (None, message) without raising."""
        score, reason = ragas_metrics.evaluate(
            "nonexistent_metric", mocker.MagicMock(), turn_scope
        )

        assert score is None
        assert "Unsupported Ragas metric" in reason


class TestFactualCorrectness:
    """Tests for ragas:factual_correctness."""

    def test_uses_mode_from_metadata(
        self,
        mock_ragas_deps: dict[str, Any],
        turn_scope: EvaluationScope,
        mocker: MockerFixture,
    ) -> None:
        """Mode/atomicity/coverage come from metric metadata."""
        metric_manager = mocker.MagicMock()
        metric_manager.get_metric_metadata.return_value = {
            "mode": "recall",
            "atomicity": "high",
        }
        metrics = RagasMetrics(**mock_ragas_deps, metric_manager=metric_manager)
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.FactualCorrectness"
        )
        mock_cls.return_value.score.return_value.value = 0.9

        score, reason = metrics.evaluate(
            "factual_correctness", mocker.MagicMock(), turn_scope
        )

        assert score == 0.9
        assert "recall" in reason
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["mode"] == "recall"
        assert kwargs["atomicity"] == "high"
        assert kwargs["coverage"] == "low"
        mock_cls.return_value.score.assert_called_once_with(
            response="A programming language.",
            reference="A programming language.",
        )

    def test_defaults_without_metric_manager(
        self,
        ragas_metrics: RagasMetrics,
        turn_scope: EvaluationScope,
        mocker: MockerFixture,
    ) -> None:
        """Without a metric manager the library default mode (f1) is used."""
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.FactualCorrectness"
        )
        mock_cls.return_value.score.return_value.value = 1.2

        score, _ = ragas_metrics.evaluate(
            "factual_correctness", mocker.MagicMock(), turn_scope
        )

        assert score == 1.0  # clamped
        assert mock_cls.call_args.kwargs["mode"] == "f1"

    def test_conversation_level_rejected(
        self, ragas_metrics: RagasMetrics, mocker: MockerFixture
    ) -> None:
        """Factual correctness is turn-level only."""
        scope = EvaluationScope(turn_idx=None, turn_data=None, is_conversation=True)

        score, reason = ragas_metrics.evaluate(
            "factual_correctness", mocker.MagicMock(), scope
        )

        assert score is None
        assert "turn-level" in reason


class TestQuotedSpansAlignment:
    """Tests for ragas:quoted_spans_alignment."""

    def test_passes_contexts_and_options(
        self,
        mock_ragas_deps: dict[str, Any],
        mocker: MockerFixture,
    ) -> None:
        """Contexts and options are forwarded to the Ragas metric."""
        metric_manager = mocker.MagicMock()
        metric_manager.get_metric_metadata.return_value = {"min_span_words": 5}
        metrics = RagasMetrics(**mock_ragas_deps, metric_manager=metric_manager)
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.QuotedSpansAlignment"
        )
        mock_cls.return_value.score.return_value.value = 0.5
        scope = EvaluationScope(
            turn_idx=0,
            turn_data=TurnData(
                turn_id="t1",
                query="q",
                response='It says "restart the service now please".',
                contexts=["restart the service now please"],
            ),
            is_conversation=False,
        )

        score, reason = metrics.evaluate(
            "quoted_spans_alignment", mocker.MagicMock(), scope
        )

        assert score == 0.5
        assert "quoted spans alignment" in reason
        assert mock_cls.call_args.kwargs == {"casefold": True, "min_span_words": 5}
        mock_cls.return_value.score.assert_called_once_with(
            response='It says "restart the service now please".',
            retrieved_contexts=["restart the service now please"],
        )

    def test_defaults_without_metric_manager(
        self,
        ragas_metrics: RagasMetrics,
        turn_scope: EvaluationScope,
        mocker: MockerFixture,
    ) -> None:
        """Without a metric manager the library defaults are used."""
        mock_cls = mocker.patch(
            "lightspeed_evaluation.core.metrics.ragas.QuotedSpansAlignment"
        )
        mock_cls.return_value.score.return_value.value = 1.0

        score, _ = ragas_metrics.evaluate(
            "quoted_spans_alignment", mocker.MagicMock(), turn_scope
        )

        assert score == 1.0
        assert mock_cls.call_args.kwargs == {"casefold": True, "min_span_words": 3}
