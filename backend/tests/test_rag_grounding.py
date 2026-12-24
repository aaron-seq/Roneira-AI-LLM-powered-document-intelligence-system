"""Retrieval quality and answer grounding.

Unit-level tests for the pieces that determine whether an answer can be
trusted: chunk-to-page mapping for citations, score thresholding, context
assembly, and the honesty signals attached to every response.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.common.helpers import extract_text_from_file
from backend.services.embedding_service import (
    EmbeddingModelUnavailable,
    EmbeddingService,
)
from backend.services.local_llm_service import LLMReply
from backend.services.retrieval_service import (
    RetrievalService,
    _rank_hybrid,
    _tokenise,
)
from backend.services.vector_index import SearchResult


class TestContextAssembly:
    """Retrieved context is fed to an LLM, so its shape matters."""

    @staticmethod
    def _result(content: str, page: int | None = None, name: str = "report.pdf"):
        metadata = {"filename": name}
        if page is not None:
            metadata["page_number"] = page
        return SearchResult(
            document_id="doc-1",
            chunk_id="doc-1_chunk_0",
            content=content,
            score=0.9,
            metadata=metadata,
        )

    def test_each_chunk_is_labelled_with_its_source(self):
        service = RetrievalService(None)
        context = service._combine_context([self._result("Revenue rose.", page=2)], 4000)
        assert "[Source 1: report.pdf, page 2]" in context
        assert "Revenue rose." in context

    def test_context_respects_the_length_budget(self):
        """An overlong context silently truncates the prompt at the model."""
        service = RetrievalService(None)
        results = [self._result("x" * 500) for _ in range(20)]
        context = service._combine_context(results, max_length=1000)
        assert len(context) <= 1200  # budget plus per-chunk headers

    def test_no_results_produce_empty_context(self):
        assert RetrievalService(None)._combine_context([], 4000) == ""

    def test_sources_are_numbered_so_an_answer_can_reference_them(self):
        service = RetrievalService(None)
        context = service._combine_context(
            [self._result("First."), self._result("Second.")], 4000
        )
        assert "[Source 1:" in context and "[Source 2:" in context


class TestLexicalFallback:
    """The no-model fallback must still perform real keyword matching."""

    @pytest.fixture
    def service(self):
        return EmbeddingService(model_name="all-MiniLM-L6-v2", use_cache=False)

    def test_identical_text_scores_near_one(self, service):
        text = "quarterly revenue increased by eighteen percent"
        a = service._generate_mock_embedding(text)
        b = service._generate_mock_embedding(text)
        assert _cosine(a, b) == pytest.approx(1.0, abs=1e-6)

    def test_shared_keywords_score_higher_than_unrelated_text(self, service):
        query = service._generate_mock_embedding("quarterly revenue growth")
        relevant = service._generate_mock_embedding(
            "The quarterly revenue growth was strong this period."
        )
        unrelated = service._generate_mock_embedding(
            "Kitchen renovation permits require council approval."
        )
        assert _cosine(query, relevant) > _cosine(query, unrelated)

    def test_vectors_are_unit_length(self, service):
        vector = service._generate_mock_embedding("some representative text")
        assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-6)

    def test_empty_text_yields_a_zero_vector(self, service):
        assert not any(service._generate_mock_embedding("   "))

    def test_vector_has_the_declared_dimension(self, service):
        assert len(service._generate_mock_embedding("text")) == service.dimension


class TestDegradedModeIsDeclared:
    """A caller must always be able to tell which backend answered."""

    @pytest.mark.asyncio
    async def test_fallback_is_reported_as_not_real(self):
        service = EmbeddingService(use_cache=False)
        await service.initialize()
        if service.is_real:
            pytest.skip("a real embedding model is installed")

        assert service.backend == "lexical-fallback"
        assert service.degraded_reason
        assert service.get_cache_stats()["embeddings_are_real"] is False

    @pytest.mark.asyncio
    async def test_require_real_model_fails_loudly(self):
        """Production must be able to refuse the fallback outright."""
        service = EmbeddingService(use_cache=False, require_real_model=True)
        try:
            await service.initialize()
        except EmbeddingModelUnavailable as exc:
            assert "REQUIRE_REAL_EMBEDDINGS" in str(exc)
        else:
            assert service.is_real, "initialize() succeeded without a real model"


class TestHybridRanking:
    """Keyword rank must rescue the chunk holding the literal term asked for.

    Vector search ranks by meaning, so a chunk *about* invoices can outrank the
    one containing "INV-2025-1001". That is the case people notice, because an
    identifier is exactly what they searched for.
    """

    @staticmethod
    def _result(chunk_id, content, score):
        return SearchResult(
            chunk_id=chunk_id,
            document_id="doc1",
            content=content,
            score=score,
            metadata={},
        )

    def test_the_chunk_with_the_exact_identifier_is_promoted(self):
        # Vector order puts the generic prose first; only the third chunk
        # actually contains the identifier.
        candidates = [
            self._result("a", "This invoice covers professional services.", 0.71),
            self._result("b", "Invoices are issued monthly to each client.", 0.70),
            self._result("c", "Invoice INV-2025-1001 total 12480.00 USD.", 0.69),
        ]

        ranked = _rank_hybrid("what is INV-2025-1001", candidates)

        assert ranked[0].chunk_id == "c"

    def test_scores_are_left_alone(self):
        """Reordering must not rewrite the similarity a citation reports."""
        candidates = [
            self._result("a", "Invoices are issued monthly.", 0.70),
            self._result("b", "Invoice INV-2025-1001 total due.", 0.69),
        ]

        ranked = _rank_hybrid("INV-2025-1001", candidates)

        assert {r.chunk_id: r.score for r in ranked} == {"a": 0.70, "b": 0.69}

    def test_a_query_matching_no_candidate_keeps_vector_order(self):
        candidates = [
            self._result("a", "Revenue grew year over year.", 0.8),
            self._result("b", "Headcount was unchanged.", 0.7),
        ]

        ranked = _rank_hybrid("zzz nonexistent term", candidates)

        assert [r.chunk_id for r in ranked] == ["a", "b"]

    def test_words_that_only_ask_are_not_keywords(self):
        """Otherwise the passage with the most small words comes first."""
        candidates = [
            self._result("policy", "What it is: the leave on the day is due.", 0.12),
            self._result("invoice", "Invoice INV-2025-1001 comes to 4200 USD.", 0.27),
        ]

        ranked = _rank_hybrid("What is the total on INV-2025-1001?", candidates)
        assert ranked[0].chunk_id == "invoice"

        by_score = sorted(candidates, key=lambda result: -result.score)
        assert _rank_hybrid("What is it about?", by_score) == by_score

    async def test_an_invoice_is_found_by_its_number_without_a_model(self, open_library):
        """Over the sample documents, where policies share more small words."""
        samples = Path(__file__).parents[2] / "docs" / "samples"
        async with open_library(model=None) as library:
            for path in sorted(samples.glob("*.pdf")):
                text, _ = await extract_text_from_file(str(path))
                await library.add(path.stem, text)
            for number in ("INV-2025-1001", "INV-2025-1007"):
                found = await library.retrieval.retrieve(
                    f"What is the total due on {number}?", owner_id="owner"
                )
                assert found.results[0].document_id == number

    def test_identifiers_survive_tokenisation(self):
        """Splitting on '-' would make INV-2025-1001 match any invoice."""
        assert "inv-2025-1001" in _tokenise("Invoice INV-2025-1001 issued")

    def test_a_term_in_every_candidate_does_not_decide_the_order(self):
        """A term with no discriminating power must not drive ranking."""
        candidates = [
            self._result("a", "invoice one", 0.9),
            self._result("b", "invoice two", 0.8),
        ]

        ranked = _rank_hybrid("invoice", candidates)

        assert [r.chunk_id for r in ranked] == ["a", "b"]


class TestChatGrounding:
    """Answers must declare whether they rest on retrieved sources."""

    def test_chat_without_indexed_documents_is_not_grounded(self, client, admin_headers):
        response = client.post(
            "/api/chat",
            headers=admin_headers,
            json={"message": "What does the Zephyr contract say?", "use_rag": True},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["grounded"] is False
        assert body["sources"] == []

    def test_an_ungrounded_answer_says_so_in_the_text(self, client, admin_headers):
        """Silently answering from parametric memory is how RAG products lie."""
        response = client.post(
            "/api/chat",
            headers=admin_headers,
            json={"message": "Summarise the acquisition terms.", "use_rag": True},
        )
        assert "could not find" in response.json()["message"].lower()

    @pytest.mark.asyncio
    async def test_a_failed_generation_is_never_reported_as_grounded(self):
        """Retrieval succeeding is not the same as an answer being produced."""
        from backend.services.chat_service import ChatService
        from backend.utils.exceptions import LLMUnavailableError

        hit = SearchResult(
            chunk_id="doc1_chunk_0",
            document_id="doc1",
            content="Total amount due: $12,480.00",
            score=0.9,
            metadata={"filename": "invoice.pdf", "page_number": 1},
        )

        class Retrieval:
            embeddings_are_real = True

            async def retrieve(self, **_):
                return SimpleNamespace(
                    results=[hit], context_results=[hit], combined_context="ctx"
                )

        class Memory:
            async def add_user_message(self, *_): ...
            async def add_assistant_message(self, *_): ...
            async def get_context_messages(self, *_):
                return []

        class Prompts:
            def build_chat_messages(self, **_):
                return [{"role": "user", "content": "q"}]

        class DeadLLM:
            settings = SimpleNamespace(ollama_model="llama3.2:3b")

            async def generate_chat_response(self, _prompt):
                raise LLMUnavailableError("The language model is unavailable.")

        service = ChatService(
            retrieval_service=Retrieval(),
            memory_service=Memory(),
            prompt_service=Prompts(),
            llm_service=DeadLLM(),
        )
        service.is_initialized = True

        response = await service.chat("What is the invoice total?")

        assert response.usage["grounded"] is False, (
            "generation failed, so no answer was built from the passages"
        )
        # The retrieved passages are still worth showing — the user can read
        # them directly — but they must not be presented as a cited answer.
        assert response.sources, "relevant passages should still be surfaced"
        assert "unavailable" in response.message.lower()
        assert "sources below" in response.message

        unsearched = await service.chat("What is the invoice total?", use_rag=False)
        assert unsearched.sources == []
        assert "sources below" not in unsearched.message

    @pytest.mark.asyncio
    async def test_llm_failure_does_not_leak_internals_into_the_answer(self):
        """Transport errors carry the configured endpoint URL."""
        from backend.services.chat_service import ChatService
        from backend.utils.exceptions import LLMUnavailableError

        class Retrieval:
            embeddings_are_real = True

            async def retrieve(self, **_):
                return SimpleNamespace(
                    results=[], context_results=[], combined_context=""
                )

        class Memory:
            async def add_user_message(self, *_): ...
            async def add_assistant_message(self, *_): ...
            async def get_context_messages(self, *_):
                return []

        class Prompts:
            def build_chat_messages(self, **_):
                return [{"role": "user", "content": "q"}]

        class LeakyLLM:
            settings = SimpleNamespace(ollama_model="llama3.2:3b")

            async def generate_chat_response(self, _prompt):
                raise LLMUnavailableError(
                    "The language model failed while generating a response.",
                    original_error=RuntimeError(
                        "connection refused to http://internal-host:11434"
                    ),
                )

        service = ChatService(
            retrieval_service=Retrieval(),
            memory_service=Memory(),
            prompt_service=Prompts(),
            llm_service=LeakyLLM(),
        )
        service.is_initialized = True

        message = (await service.chat("hello")).message
        assert "internal-host" not in message
        assert "11434" not in message

    @staticmethod
    def _chat_service():
        """Real memory and prompts around a recording retriever and model."""
        from unittest.mock import AsyncMock

        from backend.services.chat_service import ChatService

        service = ChatService(
            retrieval_service=SimpleNamespace(
                embeddings_are_real=True,
                retrieve=AsyncMock(
                    return_value=SimpleNamespace(
                        results=[], context_results=[], combined_context=""
                    )
                ),
            ),
            llm_service=SimpleNamespace(
                settings=SimpleNamespace(ollama_model="llama3.2:3b"),
                generate_chat_response=AsyncMock(return_value=LLMReply("First answer.")),
            ),
        )
        service.is_initialized = True
        return service

    @pytest.mark.asyncio
    async def test_retrieval_follows_use_rag_and_rag_top_k(self):
        """#61: the switch skips retrieval, and the count reaches it."""
        service = self._chat_service()

        await service.chat("hello", use_rag=False)
        service.retrieval.retrieve.assert_not_called()

        await service.chat("hello", use_rag=True, rag_top_k=7)
        assert service.retrieval.retrieve.await_args.kwargs["top_k"] == 7

    @pytest.mark.asyncio
    async def test_a_late_answer_cannot_land_inside_the_next_turn(self):
        """After leaving the page mid-answer, the old answer must not join the new question."""
        import asyncio

        service = self._chat_service()
        first_started, release_first = asyncio.Event(), asyncio.Event()

        async def generate(prompt):
            if "Question one" in prompt and "Question two" not in prompt:
                first_started.set()
                await release_first.wait()
                return LLMReply("Answer one.")
            return LLMReply("Answer two.")

        service.llm.generate_chat_response = generate
        abandoned = asyncio.create_task(
            service.chat("Question one", session_id="s", use_rag=False)
        )
        await first_started.wait()
        # The page dropped the unanswered question, so it counts nothing before this.
        follow_up = asyncio.create_task(
            service.chat(
                "Question two", session_id="s", use_rag=False, truncate_history_to=0
            )
        )
        await asyncio.sleep(0)
        release_first.set()
        await asyncio.gather(abandoned, follow_up)

        history = await service.get_session_history("s", owner_id=None)
        assert [m["content"] for m in history] == ["Question two", "Answer two."]
        del abandoned, follow_up
        assert not service._session_locks, "locks must not pile up"

    @pytest.mark.asyncio
    async def test_clearing_waits_for_the_answer_being_written(self):
        """Otherwise the answer arrives after the clear and is all that is left."""
        import asyncio

        service = self._chat_service()
        started, release = asyncio.Event(), asyncio.Event()

        async def generate(_prompt):
            started.set()
            await release.wait()
            return LLMReply("Late answer.")

        service.llm.generate_chat_response = generate
        answering = asyncio.create_task(
            service.chat("Question", session_id="s", use_rag=False)
        )
        await started.wait()
        clearing = asyncio.create_task(service.clear_session("s", owner_id=None))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(answering, clearing)
        assert await service.get_session_history("s", owner_id=None) == []

    @pytest.mark.asyncio
    async def test_regenerating_the_first_answer_forgets_the_old_one(self):
        """#63: truncating to 0 must reach the prompt, not only the history."""
        service = self._chat_service()
        await service.chat("Old question?", session_id="s", use_rag=False)

        await service.chat(
            "New question?", session_id="s", use_rag=False, truncate_history_to=0
        )

        prompt = service.llm.generate_chat_response.await_args.args[0]
        assert "New question?" in prompt
        assert "Old question?" not in prompt
        assert "First answer." not in prompt

    @pytest.mark.asyncio
    async def test_only_the_passages_the_model_was_given_are_cited(self):
        """The context has a length limit, so some matches never reach the model."""
        given, left_out = (
            TestContextAssembly._result("The lease ends in March."),
            TestContextAssembly._result("The deposit is 900."),
        )
        service = self._chat_service()
        service.retrieval.retrieve.return_value = SimpleNamespace(
            results=[given, left_out],
            context_results=[given],
            combined_context=given.content,
        )

        answer = await service.chat("When does the lease end?", session_id="s")

        previews = [source["content_preview"] for source in answer.sources]
        assert previews == ["The lease ends in March."]
        assert answer.usage["context_chunks"] == 1
        assert answer.usage["grounded"] is True

    def test_responses_declare_the_embedding_backend(self, client, admin_headers):
        response = client.post(
            "/api/chat", headers=admin_headers, json={"message": "hello"}
        )
        assert "embeddings_are_real" in response.json()

    def test_a_session_id_is_always_returned(self, client, admin_headers):
        """Clients need it to continue the conversation."""
        response = client.post(
            "/api/chat", headers=admin_headers, json={"message": "hello"}
        )
        assert response.json()["session_id"]


def _cosine(a, b) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    magnitude = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return dot / magnitude if magnitude else 0.0
