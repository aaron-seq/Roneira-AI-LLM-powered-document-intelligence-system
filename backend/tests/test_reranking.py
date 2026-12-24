"""Cross-encoder reranking.

docs/ARCHITECTURE.md shows what it gains, and CI measures it with the real model
(scripts/eval_retrieval.py). These tests cover the behaviour that has to hold
regardless of the model: it must never lose results,
never rewrite the scores a citation reports, and never turn its own failure
into a failed search.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from backend.api.routers import system
from backend.core.config import get_settings
from backend.services.reranking import Reranker

#: The model is an ~80MB download. Where it is absent these skip rather than
#: fail, exactly as the OCR tests do.
_probe = Reranker()


async def _available() -> bool:
    await _probe.initialize()
    return _probe.is_available


class TestAvailabilityIsHonest:
    @pytest.mark.asyncio
    async def test_a_disabled_reranker_says_so_and_does_nothing(self):
        reranker = Reranker(enabled=False)
        await reranker.initialize()

        assert reranker.is_available is False
        assert reranker.degraded_reason
        assert await reranker.rank("anything", ["a", "b"]) is None

    @pytest.mark.asyncio
    async def test_an_unloadable_model_degrades_instead_of_raising(self):
        """A missing model must not take the search down with it."""
        reranker = Reranker(model_name="not-a-real-model/does-not-exist")
        await reranker.initialize()

        assert reranker.is_available is False
        assert reranker.degraded_reason
        assert await reranker.rank("q", ["a", "b"]) is None

    @pytest.mark.asyncio
    async def test_a_single_candidate_needs_no_reranking(self):
        reranker = Reranker()
        await reranker.initialize()

        assert await reranker.rank("q", ["only one"]) is None

    async def test_a_model_that_cannot_rank_is_reported_until_it_can(self):
        reranker = Reranker()
        reranker._initialized = True
        reranker._model = SimpleNamespace(predict=Mock(side_effect=RuntimeError("/srv")))
        assert await reranker.rank("q", ["a", "b"]) is None
        assert reranker.degraded_reason == "the last attempt failed (RuntimeError)"

        reranker._model.predict = lambda pairs: [0.1, 0.9]
        assert await reranker.rank("q", ["a", "b"]) == [1, 0]
        assert reranker.degraded_reason is None


class TestHealthShowsOptionalParts:
    """Without them search is worse and scans are refused, so health must say so."""

    @pytest.fixture
    def health(self, client, app, monkeypatch):
        """Everything else works, so the overall status depends on these two."""
        container = app.state.container
        retrieval = type(container.retrieval_service)
        monkeypatch.setattr(retrieval, "embeddings_are_real", property(lambda _: True))
        monkeypatch.setattr(
            container.document_processor.llm_service,
            "check_recovery",
            AsyncMock(return_value=True),
        )

        def ask(reranker: Reranker, ocr=(True, "tesseract 5.3")) -> dict:
            monkeypatch.setattr(container.retrieval_service, "reranker", reranker)
            monkeypatch.setattr(system, "ocr_availability", lambda: ocr)
            assert client.get("/api/health/ready").status_code == 200
            return client.get("/api/health").json()

        return ask

    @staticmethod
    def _reranker(problem: str | None = None) -> Reranker:
        reranker = Reranker()
        reranker._reason = problem
        reranker._model = None if problem else object()
        return reranker

    def test_both_work(self, health):
        body = health(self._reranker())
        assert body["status"] == "healthy"
        assert body["components"]["reranking"]["status"] == "ok"
        assert body["components"]["ocr"]["status"] == "ok"

    def test_a_reranker_that_did_not_load(self, health):
        body = health(self._reranker("could not load 'typo' (OSError, see the log)"))
        assert body["status"] == body["components"]["reranking"]["status"] == "degraded"
        assert "could not load 'typo'" in body["components"]["reranking"]["detail"]

    def test_a_reranker_that_is_still_loading(self, health):
        reranker = Reranker()
        body = health(reranker)
        assert body["components"]["reranking"]["status"] == "starting"

    def test_ocr_that_does_not_work(self, health):
        body = health(self._reranker(), ocr=(False, "The tesseract binary is missing."))
        assert body["status"] == body["components"]["ocr"]["status"] == "degraded"
        assert "tesseract binary is missing" in body["components"]["ocr"]["detail"]

    def test_switched_off_is_not_a_fault(self, health, monkeypatch):
        monkeypatch.setattr(get_settings(), "enable_ocr", False)
        body = health(Reranker(enabled=False), ocr=(False, "ENABLE_OCR=false"))
        assert body["status"] == "healthy"
        for name, setting in (("reranking", "RERANK_RESULTS"), ("ocr", "ENABLE_OCR")):
            assert body["components"][name]["status"] == "disabled"
            assert f"{setting}=false" in body["components"][name]["detail"]


class TestRanking:
    @pytest.mark.asyncio
    async def test_it_ranks_the_passage_that_answers_the_question_first(self):
        if not await _available():
            pytest.skip(f"cross-encoder unavailable: {_probe.degraded_reason}")

        passages = [
            "The office cafeteria serves lunch between noon and two.",
            "Employees in their first year receive 15 days of paid time off.",
            "The car park is accessible with a staff badge.",
        ]

        order = await _probe.rank("how much annual leave do new joiners get", passages)

        assert order is not None
        assert order[0] == 1, "the PTO passage answers the question"

    @pytest.mark.asyncio
    async def test_every_candidate_survives_reranking(self):
        """Reordering must not silently drop a result."""
        if not await _available():
            pytest.skip(f"cross-encoder unavailable: {_probe.degraded_reason}")

        passages = [f"passage number {i} about invoices" for i in range(6)]

        order = await _probe.rank("invoice total", passages)

        assert order is not None
        assert sorted(order) == list(range(len(passages)))


class TestRetrievalIntegration:
    @pytest.mark.asyncio
    async def test_scores_still_mean_what_they_meant(self):
        """Cross-encoder outputs are unbounded logits, not similarities.

        Writing them into `score` would silently break RETRIEVAL_MIN_SCORE and
        the "% match" shown next to a citation, so reranking may reorder
        results but must leave their scores alone.
        """
        from backend.services.vector_index import SearchResult

        before = [
            SearchResult(
                chunk_id=f"c{i}",
                document_id="d",
                content=f"passage {i}",
                score=0.9 - i / 10,
                metadata={},
            )
            for i in range(4)
        ]
        original = {r.chunk_id: r.score for r in before}

        reranker = Reranker()
        await reranker.initialize()
        order = await reranker.rank("anything at all", [r.content for r in before])

        after = [before[i] for i in order] if order else before
        assert {r.chunk_id: r.score for r in after} == original
