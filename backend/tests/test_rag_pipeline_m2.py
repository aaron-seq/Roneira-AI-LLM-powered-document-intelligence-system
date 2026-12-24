"""Milestone 2 verification tests for RAG pipeline, services, routers, and #87 cleanup."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest


def _mint_headers(app, user_id: str) -> dict:
    token = app.state.container.auth_service.create_access_token(
        {"sub": user_id, "username": user_id, "roles": ["user"]}
    )
    return {"Authorization": f"Bearer {token}"}


class TestSessionTruncationM2:
    """#63: MemoryService.truncate_session and ChatRequest.truncate_history_to."""

    @pytest.mark.asyncio
    async def test_memory_truncate_session_keeps_prefix(self):
        from backend.services.memory_service import MemoryService

        memory = MemoryService()
        assert await memory.truncate_session("missing", 1) is False

        await memory.add_user_message("s1", "u0")
        await memory.add_assistant_message("s1", "a0")
        await memory.add_user_message("s1", "u1")
        await memory.add_assistant_message("s1", "a1")

        assert await memory.truncate_session("s1", 2) is True
        history = await memory.get_conversation_history("s1")
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", "u0"),
            ("assistant", "a0"),
        ]

        with pytest.raises(ValueError):
            await memory.truncate_session("s1", -1)

    def test_chat_endpoint_applies_truncate_history_to(self, client, app):
        headers = _mint_headers(app, "truncate_chat_user")
        session_id = "truncate-session-m2"

        r1 = client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "First question",
                "session_id": session_id,
                "use_rag": False,
            },
        )
        assert r1.status_code == 200
        r2 = client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "Second question",
                "session_id": session_id,
                "use_rag": False,
            },
        )
        assert r2.status_code == 200

        # Truncate back to first turn (2 messages: user + assistant) before sending new turn
        r3 = client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "Edited second question",
                "session_id": session_id,
                "use_rag": False,
                "truncate_history_to": 2,
            },
        )
        assert r3.status_code == 200

        history = client.get(f"/api/memory/{session_id}", headers=headers).json()
        contents = [m["content"] for m in history["messages"]]
        assert contents[0] == "First question"
        assert "Second question" not in contents
        assert "Edited second question" in contents
        client.delete(f"/api/memory/{session_id}", headers=headers)

    def test_the_chat_settings_reach_retrieval(self, client, app, monkeypatch):
        """#61: RAG off must skip retrieval, and the detail level sets top_k."""
        headers = _mint_headers(app, "chat_settings_user")
        retrieval = app.state.container.retrieval_service
        real_retrieve, asked_for = retrieval.retrieve, []

        async def spy(*args, **kwargs):
            asked_for.append(kwargs["top_k"])
            return await real_retrieve(*args, **kwargs)

        monkeypatch.setattr(retrieval, "retrieve", spy)

        def ask(**settings):
            body = {"message": "Zephyr?", "session_id": "chat-settings", **settings}
            assert client.post("/api/chat", headers=headers, json=body).status_code == 200

        ask(use_rag=False, rag_top_k=7)
        assert asked_for == []
        ask(use_rag=True, rag_top_k=7)
        assert asked_for == [7]


class TestSearchScope:
    """#64 (GAP-BE-008): only the user's own chosen documents are searched."""

    async def test_no_documents_means_no_search(self, open_library, monkeypatch):
        async with open_library() as library:
            await library.add()
            monkeypatch.setattr(
                library.index,
                "embed",
                AsyncMock(side_effect=AssertionError("nothing to compare with")),
            )
            for options in ({"document_ids": []}, {"owner_id": "nobody"}):
                context = await library.retrieval.retrieve(
                    "zebra", **{"owner_id": "owner", **options}
                )
                assert context.total_chunks == 0
                assert context.results == []

    @pytest.mark.parametrize("model", [None, "some-model"])
    @pytest.mark.parametrize("foreign_chunks", [6, 101])
    async def test_better_matches_of_others_do_not_hide_a_users_own(
        self, open_library, model, foreign_chunks
    ):
        async with open_library(model=model) as library:
            clause = "zephyr quarterly revenue alpha beta gamma. "
            await library.add(
                "theirs", clause.ljust(1000, ".") * foreign_chunks, owner_id="other"
            )
            stats = await library.index.get_stats()
            assert stats["document_count"] >= foreign_chunks
            await library.add("mine", "zephyr milestone contract terms")

            for document_ids in (None, ["mine"], ["theirs", "mine"]):
                assert await library.find(
                    "zephyr quarterly revenue",
                    top_k=3,
                    min_score=0.0,
                    document_ids=document_ids,
                ) == ["mine"]

    async def test_a_long_list_of_documents(self, open_library):
        """More ids than one SQL statement can take."""
        async with open_library() as library:
            await library.add("mine")
            await library.add("not-asked-for")
            many = [f"missing-{i}" for i in range(40_000)]
            assert await library.find("zebra lease", document_ids=many) == []
            assert await library.find("zebra lease", document_ids=[*many, "mine"]) == [
                "mine"
            ]


class TestKeywordOnlyRetrieval:
    """#96: without a model, the semantic threshold dropped literal matches."""

    INVOICE = (
        "INVOICE Meridian Consulting Group Invoice Date: December 27, 2025 "
        "BILL TO: Vector Dynamics Corp Attention: Amanda Foster Cloud "
        "Infrastructure Setup 38 hours Database Optimization 18 hours Storage "
        "Devices 2 units Subtotal: $13720.00 Shipping: $50.00 TOTAL DUE: $14191.89"
    )

    async def test_a_passage_must_share_a_word_with_the_question(
        self, open_library, monkeypatch
    ):
        async with open_library(model=None) as library:
            service = library.retrieval
            assert not service.embeddings_are_real
            await library.add("invoice", self.INVOICE)

            async def found(query, **kwargs):
                context = await service.retrieve(query, owner_id="owner", **kwargs)
                return [result.score for result in context.results]

            matches = await found("What is the total due?")
            assert matches and matches[0] < service.min_score, "the case the bug needs"
            assert await found("database optimization")
            assert await found("What is the capital of France?") == []
            assert await found("Who is it?") == []
            # A caller's own cutoff is still a cutoff.
            assert await found("What is the total due?", min_score=0.9) == []
            assert await found("What is the capital of France?", min_score=0.0)

            # With a model loaded the threshold applies again.
            monkeypatch.setattr(type(service.embedding_service), "is_real", True)
            assert await found("What is the total due?") == []


class TestTextSplitterAndPaginationM2:
    """#74: recursive splitter order/overlap/offsets and page-scoped indexing."""

    @pytest.mark.parametrize(("size", "overlap"), [(100, 50), (100, 99), (200, 100)])
    @pytest.mark.parametrize(
        "text",
        [
            "\n".join(f"        value_{i} = {i}" for i in range(60)),
            "Hi\n\n" + "word " * 18 + "end.\n\n" + "x" * 60 + "\n\n" + "y" * 60,
            "The same line again.\n" * 40,
        ],
    )
    def test_offsets_are_true_when_the_overlap_is_large(self, text, size, overlap):
        """A short chunk can be carried whole into the next one."""
        from backend.services.text_splitter_service import TextSplitterService

        chunks = TextSplitterService().split_document(
            text, chunk_size=size, chunk_overlap=overlap
        )
        assert len(chunks) > 1
        for chunk in chunks:
            assert text[chunk.start_char : chunk.end_char] == chunk.content

        # Unique characters split the same way and can match one place only.
        unique = "".join(
            chr(0xF0000 + i) if c.isalnum() else c for i, c in enumerate(text)
        )
        expected = TextSplitterService().split_document(
            unique, chunk_size=size, chunk_overlap=overlap
        )
        assert [c.start_char for c in chunks] == [c.start_char for c in expected]

    def test_recursive_splitter_preserves_order_and_tracks_true_offsets(self):
        from backend.services.text_splitter_service import (
            RecursiveCharacterTextSplitter,
            TextSplitterService,
        )

        text = (
            "Short intro paragraph.\n\n"
            + ("Oversized middle sentence with many words. " * 4).strip()
            + "\n\nShort closing paragraph."
        )
        splitter = RecursiveCharacterTextSplitter(chunk_size=70, chunk_overlap=10)
        chunks = splitter.split_text(text)

        assert chunks[0].content.startswith("Short intro paragraph.")
        assert chunks[-1].content.endswith("Short closing paragraph.")
        for chunk in chunks:
            assert text[chunk.start_char : chunk.end_char] == chunk.content

        # Explicit chunk_overlap=0 must not fall back to default_chunk_overlap
        svc = TextSplitterService(default_chunk_size=50, default_chunk_overlap=20)
        no_overlap = svc.split_document(
            "Alpha beta gamma delta. Epsilon zeta eta theta. Iota kappa.",
            chunk_size=30,
            chunk_overlap=0,
        )
        from itertools import pairwise

        assert len(no_overlap) >= 2
        for prev, curr in pairwise(no_overlap):
            assert curr.start_char >= prev.end_char

        # keep_separator=False should not join words without separator when merging
        no_sep = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=0, keep_separator=False
        )
        merged = no_sep.split_text("First line\n\nSecond line")
        assert merged[0].content == "First line\n\nSecond line"

    def test_a_printed_page_label_is_text_and_not_a_page_break(self):
        from backend.common.helpers import iter_pages, strip_page_markers

        sample = "--- Page 5 ---\n[Page 1]\nAlpha.\n--- Page 6 ---\n   \n--- Page 7 ---\nGamma."
        assert iter_pages(sample) == [(5, "[Page 1]\nAlpha."), (7, "Gamma.")]
        cleaned = strip_page_markers(sample)
        assert "--- Page" not in cleaned
        assert "Alpha." in cleaned and "Gamma." in cleaned

    async def test_chunks_keep_to_their_page_and_empty_pages_have_none(
        self, open_library
    ):
        content = (
            "--- Page 1 ---\nFirst page details.\n"
            "--- Page 2 ---\n   \n"
            "--- Page 3 ---\nThird page details."
        )
        async with open_library() as library:
            index = await library.retrieval.prepare_index("doc", content)
            assert [
                (c["chunk_index"], c["page_number"], c["content"]) for c in index.chunks
            ] == [(0, 1, "First page details."), (1, 3, "Third page details.")]

            await library.add(text="Old text about zebras.")
            for text, pages in ((content, [1, 3]), ("--- Page 1 ---\n \n", [])):
                result = await library.processor.reindex_document(
                    "doc", "owner", content=text
                )
                assert result["success"] is True
                assert result["chunks_indexed"] == len(pages)
                found = await library.index.search("page details", owner_id="owner")
                assert sorted(r.metadata["page_number"] for r in found) == pages


class TestLocalLLMHealthAndFallbackM2:
    """#77 & #61: runtime LLM degradation/recovery, prompt/parse cleanup, extractive fallback."""

    @pytest.mark.asyncio
    async def test_runtime_failure_degrades_and_recovers_health(self, client, app):
        llm = app.state.container.llm_service
        orig_init = llm.is_initialized
        orig_client = llm.client
        orig_degraded = llm._runtime_degraded
        orig_reason = llm._degraded_reason

        try:
            llm.is_initialized = True
            llm._runtime_degraded = False
            llm._degraded_reason = None

            class FailingClient:
                async def post(self, *_args, **_kwargs):
                    raise httpx.ReadTimeout("timed out")

            llm.client = FailingClient()
            # Trigger runtime degradation via enhance_document_data
            bad_res = await llm.enhance_document_data("Some document text.", {})
            assert bad_res["enrichment"] == "unavailable"
            assert bad_res["confidence"] is None
            assert "timed out" not in bad_res["summary"].lower()
            assert llm.is_available is False

            health_deg = client.get("/api/health").json()
            assert health_deg["components"]["llm"]["status"] == "degraded"
            assert health_deg["status"] == "degraded"

            # Now simulate recovery on a subsequent call
            class HealthyClient:
                async def post(self, *_args, **_kwargs):
                    return SimpleNamespace(
                        status_code=200,
                        json=lambda: {
                            "response": '```json\n{"summary": "Clean summary", "confidence": 0.9}\n```'
                        },
                    )

            llm.client = HealthyClient()
            good_res = await llm.enhance_document_data("Some document text.", {})
            assert good_res["enrichment"] == "completed"
            assert good_res["summary"] == "Clean summary"
            assert good_res["confidence"] == 0.9
            assert llm.is_available is True

            health_ok = client.get("/api/health").json()
            assert health_ok["components"]["llm"]["status"] == "ok"
            assert llm.settings.ollama_model in health_ok["components"]["llm"]["detail"]
        finally:
            llm.is_initialized = orig_init
            llm.client = orig_client
            llm._runtime_degraded = orig_degraded
            llm._degraded_reason = orig_reason

    @pytest.mark.asyncio
    async def test_prompt_cleanup_partial_parse_and_processor_extractive_fallback(self):
        from backend.services.document_processor import DocumentProcessorService
        from backend.services.local_llm_service import LocalLLMService

        llm = LocalLLMService()
        prompt = llm._create_document_analysis_prompt("Body text", {"filename": "a.txt"})
        assert "# Limit text" not in prompt

        partial = await llm._parse_ai_response("not valid json at all", "Hello world.")
        assert partial["enrichment"] == "partial"
        assert partial["confidence"] is None
        assert partial["summary"] == ""

        # DocumentProcessorService._enrich uses extractive summary when enrichment != completed
        llm.is_initialized = True
        llm.enhance_document_data = AsyncMock(
            return_value={"summary": "", "enrichment": "unavailable", "confidence": None}
        )
        processor = DocumentProcessorService(
            repository=SimpleNamespace(),
            retrieval_service=SimpleNamespace(),
            llm_service=llm,
        )
        enriched = await processor._enrich(
            "ACME revenue rose 10 percent.",
            {"filename": "r.txt"},
            {"enhance_with_ai": True},
        )
        assert enriched["summary_source"] in ("extractive", "verbatim")
        assert "ACME revenue" in enriched["summary"]


class TestGuardrailNoQueryCorruptionM2:
    """#82: container GuardrailService disables auto_mask_pii so queries stay intact."""

    def test_chat_does_not_mask_email_in_user_query(self, client, app):
        assert app.state.container.guardrail_service.auto_mask_pii is False

        headers = _mint_headers(app, "guardrail_query_user")
        payload = b"Primary engineering contact is alice.engineer@example.org for Zephyr."
        up = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("contacts.txt", payload, "text/plain")},
        )
        assert up.status_code == 202
        doc_id = up.json()["document_id"]

        import time

        for _ in range(100):
            st = client.get(f"/api/documents/{doc_id}/status", headers=headers).json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        chat_resp = client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "Who uses alice.engineer@example.org?",
                "use_rag": True,
                "session_id": "guardrail-sess-m2",
            },
        )
        assert chat_resp.status_code == 200
        # Ensure unmasked email remained in memory/history
        hist = client.get("/api/memory/guardrail-sess-m2", headers=headers).json()
        assert "alice.engineer@example.org" in hist["messages"][0]["content"]

        client.delete(f"/api/documents/{doc_id}", headers=headers)
        client.delete("/api/memory/guardrail-sess-m2", headers=headers)


class TestDeadCodeCleanupM2:
    """#87: verified unused symbols removed while active services remain intact."""

    def test_dead_symbols_removed_and_active_symbols_preserved(self, client):
        from backend.models import chat_models
        from backend.observability import structured_logging
        from backend.services import (
            chat_service,
            entity_extraction_service,
            guardrail_service,
            local_llm_service,
            pii_detection_service,
            retrieval_service,
            summarization_service,
        )

        # Removed dead symbols
        assert not hasattr(chat_service.ChatService, "stream_chat")
        assert not hasattr(chat_service.ChatService, "index_document")
        assert "stream" not in chat_models.ChatRequest.model_fields
        assert not hasattr(local_llm_service.LocalLLMService, "summarize_text")
        assert not hasattr(retrieval_service.RetrievalService, "retrieve_for_document")
        assert not hasattr(structured_logging, "setup_structured_logging")
        assert not hasattr(structured_logging, "RequestContextMiddleware")
        assert not hasattr(guardrail_service.ContentFilter, "check_profanity")
        assert not hasattr(pii_detection_service, "PIIRedactor")
        assert not hasattr(entity_extraction_service, "EntityExtractionService")
        assert not hasattr(entity_extraction_service, "NEREntityExtractor")
        assert not hasattr(entity_extraction_service, "RelationshipExtractor")
        assert not hasattr(summarization_service, "AbstractiveSummarizer")
        assert not hasattr(summarization_service, "DocumentSummarizer")

        # Kept active symbols (used by document_insights & tests)
        assert hasattr(pii_detection_service, "PIIDetectionService")
        assert hasattr(pii_detection_service, "PIIDetector")
        assert hasattr(entity_extraction_service, "PatternEntityExtractor")
        assert hasattr(summarization_service, "ExtractiveSummarizer")
        assert hasattr(summarization_service, "ExtractiveSummary")
        assert hasattr(guardrail_service, "PIIDetector")

        # OpenAPI /api/documents/upload must not expose dead extract_tables / extract_images
        schema = client.get("/api/openapi.json").json()
        upload_op = schema["paths"]["/api/documents/upload"]["post"]
        body_schema_ref = upload_op["requestBody"]["content"]["multipart/form-data"][
            "schema"
        ]["$ref"].split("/")[-1]
        upload_props = schema["components"]["schemas"][body_schema_ref]["properties"]
        assert "extract_tables" not in upload_props
        assert "extract_images" not in upload_props


class TestReviewRemediationsM2:
    """Failure-recovery and scoping behaviour found in code review."""

    def test_supported_formats_exposes_safe_ocr_reason(self, client):
        """/formats/supported includes safe ocr_reason without leaking host paths."""
        resp = client.get("/api/documents/formats/supported")
        assert resp.status_code == 200
        body = resp.json()
        assert "ocr_reason" in body
        if not body["ocr_available"]:
            assert body["ocr_reason"]
            assert "C:\\" not in body["ocr_reason"]

    @pytest.mark.asyncio
    async def test_llm_recovers_on_enrichment_after_cooldown(self):
        """DocumentProcessorService._enrich recovers after transient Ollama outage once cooldown passes."""
        from backend.services.document_processor import DocumentProcessorService
        from backend.services.local_llm_service import LocalLLMService

        llm = LocalLLMService()
        llm.is_initialized = True
        calls = {"tags": 0, "gen": 0}

        class FakeClient:
            async def get(self, url):
                calls["tags"] += 1
                models = [{"name": llm.settings.ollama_model}]
                return SimpleNamespace(status_code=200, json=lambda: {"models": models})

            async def post(self, url, json=None):
                calls["gen"] += 1
                if calls["gen"] == 1:
                    return SimpleNamespace(status_code=503, text="down")
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "response": '{"summary": "Recovered summary", "key_points": [], "confidence": 0.9}'
                    },
                )

        llm.client = FakeClient()
        processor = DocumentProcessorService(None, None, llm)

        first = await processor._enrich(
            "Some sample text with multiple sentences.", {}, {"enhance_with_ai": True}
        )
        assert first["enrichment"] == "unavailable"
        assert llm.is_available is False

        # Simulate elapsed cooldown
        llm._next_probe_at = 0.0
        second = await processor._enrich(
            "Some sample text with multiple sentences.", {}, {"enhance_with_ai": True}
        )
        assert second["enrichment"] == "completed"
        assert second["summary"] == "Recovered summary"
        assert llm.is_available is True
