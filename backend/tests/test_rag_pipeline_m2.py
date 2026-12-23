"""Milestone 2 verification tests for RAG pipeline, services, routers, and #87 cleanup."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.repositories.document_repository import ANY_OWNER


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


class TestRetrievalScopingAndTelemetryM2:
    """#64 (GAP-BE-008) & #73: push-down RetrievalScope and Chroma telemetry opt-out."""

    @pytest.mark.asyncio
    async def test_chromadb_telemetry_disabled_and_client_settings_set(
        self, tmp_path, monkeypatch
    ):
        import backend.services.vector_store_service as vs

        assert os.environ.get("ANONYMIZED_TELEMETRY") == "False"

        captured = []

        class DummyClient:
            def __init__(self, *args, **kwargs):
                captured.append(kwargs.get("settings"))

            def get_or_create_collection(self, **_kwargs):
                return SimpleNamespace(metadata={})

        monkeypatch.setattr(vs.chromadb, "Client", DummyClient)
        monkeypatch.setattr(vs.chromadb, "PersistentClient", DummyClient)

        s_mem = vs.VectorStoreService(collection_name="t_mem")
        await s_mem.initialize()
        s_disk = vs.VectorStoreService(
            collection_name="t_disk", persist_directory=str(tmp_path / "chroma_dir")
        )
        await s_disk.initialize()

        assert len(captured) == 2
        assert all(
            setting is not None and setting.anonymized_telemetry is False
            for setting in captured
        )

    @pytest.mark.asyncio
    async def test_empty_document_ids_short_circuits_without_searching(
        self, tmp_path, monkeypatch
    ):
        from backend.services.retrieval_service import RetrievalService

        service = RetrievalService(
            collection_name="short_circuit_m2",
            persist_directory=str(tmp_path / "vec"),
            require_real_embeddings=False,
        )
        await service.initialize()

        monkeypatch.setattr(
            service.embedding_service,
            "embed_text",
            AsyncMock(side_effect=AssertionError("embed_text must not be called")),
        )
        monkeypatch.setattr(
            service.vector_store,
            "search",
            AsyncMock(
                side_effect=AssertionError("vector_store.search must not be called")
            ),
        )

        ctx = await service.retrieve("anything", document_ids=[])
        assert ctx.total_chunks == 0
        assert ctx.results == []
        await service.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("real_embeddings", [False, True])
    @pytest.mark.parametrize("foreign_chunks", [6, 101])
    async def test_chromadb_scope_prevents_tenant_starvation(
        self, tmp_path, monkeypatch, foreign_chunks, real_embeddings
    ):
        from backend.services.retrieval_service import RetrievalService

        service = RetrievalService(
            collection_name="starvation_chroma_m2",
            persist_directory=str(tmp_path / "vec_starve"),
            require_real_embeddings=False,
        )
        await service.initialize()

        # Tenant B holds better-matching chunks, in the larger case more than any
        # fixed over-fetch would step past.
        foreign = await service.index_document(
            document_id="b-doc",
            content="\n\n".join(
                ["zephyr quarterly revenue alpha beta gamma"] * foreign_chunks
            ),
            owner_id="tenant_b",
            chunk_size=45,
            chunk_overlap=0,
        )
        assert foreign.chunks_indexed == foreign_chunks

        # Tenant A indexes 1 matching document
        await service.index_document(
            document_id="a-doc-0",
            content="zephyr milestone contract terms",
            owner_id="tenant_a",
        )

        # A loaded model only changes the vectors; this selects its scoring path.
        monkeypatch.setattr(type(service.embedding_service), "is_real", real_embeddings)
        ctx = await service.retrieve(
            query="zephyr quarterly revenue",
            top_k=3,
            min_score=0.0,
            owner_id="tenant_a",
            document_ids=["a-doc-0"],
        )
        assert [r.document_id for r in ctx.results] == ["a-doc-0"]
        await service.cleanup()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reached", [[], ["far"]])
    async def test_a_chunk_the_index_cannot_reach_is_still_found(self, tmp_path, reached):
        """Chroma's index skips some chunks when many near-copies surround them."""
        from backend.services.vector_store_service import (
            RetrievalScope,
            VectorDocument,
            VectorStoreService,
        )

        store = VectorStoreService(
            collection_name="unreachable_m2", persist_directory=str(tmp_path / "vec")
        )
        await store.initialize()
        await store.add_documents(
            [
                VectorDocument(
                    chunk_id=name,
                    document_id="mine" if owner == "me" else "theirs",
                    content=name,
                    embedding=vector,
                    metadata={"owner_id": owner},
                )
                for name, owner, vector in [
                    ("far", "me", [0.0, 1.0, 0.0]),
                    ("near", "me", [1.0, 0.1, 0.0]),
                    ("foreign", "other", [1.0, 0.0, 0.0]),
                ]
            ]
        )
        mine = RetrievalScope(owner_id="me", document_ids=["mine"])
        expected = await store.search([1.0, 0.0, 0.0], top_k=3, scope=mine)

        real = store._collection
        page = {
            "ids": [reached],
            "distances": [[1.0 for _ in reached]],
            "metadatas": [[{"owner_id": "me", "document_id": "mine"} for _ in reached]],
            "documents": [reached],
        }

        def get(where=None, include=(), **ids):
            # What Chroma does once 32,767 chunks match.
            if where and "metadatas" in include:
                raise RuntimeError("too many SQL variables")
            return real.get(where=where, include=include, **ids)

        store._collection = SimpleNamespace(
            count=real.count, get=get, query=lambda **_: page
        )
        found = await store.search([1.0, 0.0, 0.0], top_k=3, scope=mine)

        assert [r.chunk_id for r in found] == ["near", "far"]
        assert [r.score for r in found] == pytest.approx(
            [r.score for r in expected], abs=1e-4
        )
        assert found[0].metadata == expected[0].metadata

        def too_many(**_):
            raise RuntimeError("too many SQL variables")

        store._collection.get = too_many
        kept = await store.search([1.0, 0.0, 0.0], top_k=3, scope=mine)
        assert [r.chunk_id for r in kept] == reached

        store._collection = real
        nobody = RetrievalScope(owner_id="me", document_ids=["missing"])
        assert await store.search([1.0, 0.0, 0.0], top_k=3, scope=nobody) == []

    @pytest.mark.asyncio
    async def test_in_memory_and_chroma_legacy_ownerless_rules(self, tmp_path):
        from backend.services.vector_store_service import (
            InMemoryVectorStore,
            RetrievalScope,
            VectorDocument,
            VectorStoreService,
        )

        # InMemoryVectorStore: ownerless chunk allowed ONLY when document_ids matches
        mem = InMemoryVectorStore()
        mem.add_documents(
            [
                VectorDocument("c_legacy", "doc_legacy", "alpha", [1.0, 0.0], {}),
                VectorDocument(
                    "c_other", "doc_other", "alpha", [1.0, 0.0], {"owner_id": "bob"}
                ),
                VectorDocument(
                    "c_alice", "doc_alice", "alpha", [1.0, 0.0], {"owner_id": "alice"}
                ),
            ]
        )

        by_owner_only = mem.search(
            [1.0, 0.0], top_k=10, scope=RetrievalScope(owner_id="alice")
        )
        assert [r.chunk_id for r in by_owner_only] == ["c_alice"]

        with_doc_ids = mem.search(
            [1.0, 0.0],
            top_k=10,
            scope=RetrievalScope(
                owner_id="alice", document_ids=["doc_legacy", "doc_alice"]
            ),
        )
        assert {r.chunk_id for r in with_doc_ids} == {"c_legacy", "c_alice"}

        # ChromaDB VectorStoreService: empty doc list returns [], and >500 doc_ids are
        # queried in batches with the explicit list still honoured
        vs = VectorStoreService(
            collection_name="legacy_chroma_m2",
            persist_directory=str(tmp_path / "vec_legacy"),
            embedding_dimension=2,
        )
        await vs.initialize()
        await vs.add_documents(
            [
                VectorDocument("c_leg", "doc_leg", "legacy", [1.0, 0.0], {}),
                VectorDocument(
                    "c_al", "doc_al", "owned", [1.0, 0.0], {"owner_id": "alice"}
                ),
            ]
        )
        assert (
            await vs.search([1.0, 0.0], top_k=5, scope=RetrievalScope(document_ids=[]))
            == []
        )
        hits_leg = await vs.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(owner_id="alice", document_ids=["doc_leg"]),
        )
        assert [h.document_id for h in hits_leg] == ["doc_leg"]

        many_ids = [f"doc_{i}" for i in range(550)]
        hits_many = await vs.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(owner_id="alice", document_ids=many_ids),
        )
        assert hits_many == []

        # Ids beyond the first batch of 500 are still searched, ownerless legacy included.
        hits_batched = await vs.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(
                owner_id="alice", document_ids=[*many_ids, "doc_al", "doc_leg"]
            ),
        )
        assert {h.document_id for h in hits_batched} == {"doc_al", "doc_leg"}
        await vs.cleanup()


class TestKeywordOnlyRetrieval:
    """#96: without a model, the semantic threshold dropped literal matches."""

    INVOICE = (
        "INVOICE Meridian Consulting Group Invoice Date: December 27, 2025 "
        "BILL TO: Vector Dynamics Corp Attention: Amanda Foster Cloud "
        "Infrastructure Setup 38 hours Database Optimization 18 hours Storage "
        "Devices 2 units Subtotal: $13720.00 Shipping: $50.00 TOTAL DUE: $14191.89"
    )

    @pytest.mark.asyncio
    async def test_a_passage_must_share_a_word_with_the_question(
        self, tmp_path, monkeypatch
    ):
        from backend.services.retrieval_service import RetrievalService

        # CI has a model installed, so ask for the fallback explicitly.
        monkeypatch.setattr(
            "backend.services.embedding_service._load_sentence_transformers",
            lambda: False,
        )
        service = RetrievalService(
            collection_name="keyword_only",
            persist_directory=str(tmp_path / "vec_keyword"),
            require_real_embeddings=False,
        )
        await service.initialize()
        assert not service.embeddings_are_real
        await service.index_document("invoice", self.INVOICE)

        async def found(query, **kwargs):
            return [r.score for r in (await service.retrieve(query, **kwargs)).results]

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
        await service.cleanup()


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

    @pytest.mark.asyncio
    async def test_index_document_is_page_scoped_and_skips_marker_only_pages(
        self, tmp_path
    ):
        from backend.services.retrieval_service import RetrievalService

        service = RetrievalService(
            collection_name="page_scoped_m2",
            persist_directory=str(tmp_path / "vec_pages"),
            require_real_embeddings=False,
        )
        await service.initialize()

        content = (
            "--- Page 1 ---\nFirst page details.\n"
            "--- Page 2 ---\n   \n"
            "--- Page 3 ---\nThird page details."
        )
        result = await service.index_document(
            document_id="doc-pages", content=content, owner_id="u1"
        )
        assert result.success
        assert result.chunks_indexed == 2
        assert [c["chunk_index"] for c in result.chunk_records] == [0, 1]
        assert [c["page_number"] for c in result.chunk_records] == [1, 3]
        for rec in result.chunk_records:
            assert "--- Page" not in rec["content"]
        await service.cleanup()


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


class TestChromaProvenanceAndBatchingM2:
    """#79: metadata provenance, mismatch warning without wipe, and <=500 batching."""

    @pytest.mark.asyncio
    async def test_provenance_metadata_and_mismatch_warning_without_wipe(
        self, tmp_path, caplog
    ):
        from backend.services.retrieval_service import RetrievalService
        from backend.services.vector_store_service import VectorStoreService

        vec_dir = str(tmp_path / "vec_prov")
        retrieval = RetrievalService(
            collection_name="prov_col",
            persist_directory=vec_dir,
            embedding_model="all-MiniLM-L6-v2",
            require_real_embeddings=False,
        )
        await retrieval.initialize()
        await retrieval.index_document(
            document_id="doc-prov",
            content="Provenance check text.",
            owner_id="u1",
        )
        col_meta = retrieval.vector_store._collection.metadata
        assert col_meta["embedding_model"] == "all-MiniLM-L6-v2"
        assert col_meta["embedding_dimension"] == 384
        # The collection is created before the backend is known; chunks record it.
        assert "embedding_backend" not in col_meta
        client_settings = retrieval.vector_store._client.get_settings()
        assert client_settings.anonymized_telemetry is False
        stored = retrieval.vector_store._collection.get(
            where={"document_id": "doc-prov"}, include=["metadatas"]
        )
        chunk_meta = stored["metadatas"][0]
        assert chunk_meta["embedding_model"] == "all-MiniLM-L6-v2"
        assert chunk_meta["embedding_dimension"] == 384
        assert chunk_meta["embedding_backend"] == retrieval.embedding_service.backend
        await retrieval.cleanup()

        # Reopen with different dimension/model -> logs warning and keeps chunks
        reopened = VectorStoreService(
            collection_name="prov_col",
            persist_directory=vec_dir,
            embedding_dimension=768,
            embedding_model="all-mpnet-base-v2",
        )
        with caplog.at_level(logging.WARNING):
            await reopened.initialize()
        assert any("mismatch" in rec.message.lower() for rec in caplog.records)
        assert reopened._collection.count() == 1

        # Collections from before the dimension was recorded are measured instead.
        caplog.clear()
        reopened._client.create_collection("legacy_col").add(
            ids=["a"], embeddings=[[0.1] * 384], documents=["Old clause."]
        )
        await reopened.cleanup()
        legacy = VectorStoreService(
            collection_name="legacy_col",
            persist_directory=vec_dir,
            embedding_dimension=768,
        )
        with caplog.at_level(logging.WARNING):
            await legacy.initialize()
        assert "existing=384, configured=768" in caplog.text
        await legacy.cleanup()

    @pytest.mark.asyncio
    async def test_backend_switch_across_restarts_warns_only_over_foreign_vectors(
        self, tmp_path, caplog
    ):
        import numpy as np

        from backend.services.retrieval_service import RetrievalService

        async def boot(real):
            """Deferred startup: the store opens before the backend is known."""
            service = RetrievalService(
                collection_name="backend_switch",
                persist_directory=str(tmp_path / "vec_switch"),
                require_real_embeddings=False,
            )
            embedder = service.embedding_service

            async def load():
                if real:
                    embedder.model = SimpleNamespace(
                        encode=lambda texts, **_: np.ones((len(texts), 384))
                    )
                embedder.is_initialized = True

            embedder._load = load
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                await service.initialize_deferred()
                await service.ensure_ready()
            warned = any("embedding_backend mismatch" in m for m in caplog.messages)
            return service, warned

        service, warned = await boot(real=False)
        assert not warned
        await service.cleanup()

        service, warned = await boot(real=True)
        assert not warned, "the collection is still empty"
        indexed = await service.index_document("doc-switch", "Zephyr terms.")
        assert indexed.success
        await service.cleanup()

        service, warned = await boot(real=True)
        assert not warned, "same backend as the stored vectors"
        await service.cleanup()

        service, warned = await boot(real=False)
        assert warned
        await service.cleanup()

    @pytest.mark.asyncio
    async def test_an_unreadable_collection_is_not_swapped_for_an_empty_one(
        self, tmp_path, monkeypatch
    ):
        """New uploads would then be lost at the next restart."""
        import chromadb

        from backend.services.vector_store_service import VectorStoreService

        chromadb.PersistentClient(path=str(tmp_path)).create_collection("damaged")

        def unreadable(*_args, **_kwargs):
            raise RuntimeError("Error loading hnsw index")

        monkeypatch.setattr(chromadb.Collection, "get", unreadable)
        vs = VectorStoreService(
            collection_name="damaged",
            persist_directory=str(tmp_path),
            embedding_dimension=3,
        )
        await vs.initialize()
        assert (await vs.get_stats())["backend"] == "chromadb"
        await vs.cleanup()

    @pytest.mark.asyncio
    async def test_chromadb_add_and_delete_batch_at_max_500(self, tmp_path):
        from backend.services.vector_store_service import (
            VectorDocument,
            VectorStoreService,
        )

        vs = VectorStoreService(
            collection_name="batch_col",
            persist_directory=str(tmp_path / "vec_batch"),
            embedding_dimension=3,
        )
        await vs.initialize()

        add_sizes = []
        orig_add = vs._collection.add

        def spy_add(*args, **kwargs):
            add_sizes.append(len(kwargs["ids"]))
            return orig_add(*args, **kwargs)

        vs._collection.add = spy_add

        docs = [
            VectorDocument(
                chunk_id=f"doc_b_chunk_{i}",
                document_id="doc_b",
                content=f"chunk {i}",
                embedding=[1.0, 0.0, 0.0],
                metadata={"chunk_index": i},
            )
            for i in range(1100)
        ]
        added = await vs.add_documents(docs)
        assert added == 1100
        assert add_sizes == [500, 500, 100]

        del_sizes = []
        orig_del = vs._collection.delete

        def spy_del(*args, **kwargs):
            del_sizes.append(len(kwargs["ids"]))
            return orig_del(*args, **kwargs)

        vs._collection.delete = spy_del
        deleted = await vs.delete_document("doc_b")
        assert deleted == 1100
        assert del_sizes == [500, 500, 100]
        await vs.cleanup()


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

    @pytest.mark.asyncio
    async def test_marker_only_reindex_deletes_stale_vectors(self, tmp_path):
        """Marker-only content still deletes old vectors rather than leaving stale hits."""
        from backend.services.retrieval_service import RetrievalService

        retrieval = RetrievalService(
            collection_name="marker_cleanup_test",
            persist_directory=str(tmp_path / "vecs"),
            require_real_embeddings=False,
        )
        await retrieval.initialize()
        await retrieval.index_document(
            document_id="doc-marker-1",
            content="Alpha quarterly earnings report.",
            owner_id="user-1",
        )
        before = await retrieval.vector_store.search(
            [0.0]
            * len((await retrieval.embedding_service.embed_text("Alpha")).embedding),
            top_k=5,
        )
        assert any(r.document_id == "doc-marker-1" for r in before)

        res = await retrieval.index_document(
            document_id="doc-marker-1",
            content="--- Page 1 ---\n\n--- Page 2 ---",
            owner_id="user-1",
        )
        assert res.success is True
        assert res.chunks_indexed == 0
        after = await retrieval.vector_store.get_stats()
        assert after["document_count"] == 0
        await retrieval.cleanup()

    @pytest.mark.asyncio
    async def test_process_document_sync_chunks_failure_cleans_up_vectors(
        self, tmp_path, monkeypatch
    ):
        """Failing sync_chunks during process_document purges newly added vectors."""
        from backend.core.database import DatabaseManager
        from backend.repositories.document_repository import DocumentRepository
        from backend.services.document_processor import DocumentProcessorService
        from backend.services.local_llm_service import LocalLLMService
        from backend.services.retrieval_service import RetrievalService

        db = DatabaseManager(database_url=f"sqlite+aiosqlite:///{tmp_path / 'mf01.db'}")
        await db.initialize()
        repo = DocumentRepository(db)
        retrieval = RetrievalService(
            collection_name="mf01_proc_cleanup",
            persist_directory=str(tmp_path / "vecs"),
            require_real_embeddings=False,
        )
        await retrieval.initialize()
        processor = DocumentProcessorService(repo, retrieval, LocalLLMService())

        src = tmp_path / "doc.txt"
        src.write_text("Zephyr contract terms section one.", encoding="utf-8")
        await repo.create(
            document_id="doc-sync-fail",
            owner_id="u-sync",
            filename="doc.txt",
            size_bytes=src.stat().st_size,
            checksum="abc",
            storage_path=str(src),
        )

        async def broken_sync(*args, **kwargs):
            raise RuntimeError("Simulated DB commit error")

        monkeypatch.setattr(repo, "sync_chunks", broken_sync)
        await processor.process_document(
            document_id="doc-sync-fail",
            owner_id="u-sync",
            file_path=str(src),
            options={"enhance_with_ai": False},
            filename="doc.txt",
        )
        stats = await retrieval.vector_store.get_stats()
        assert stats["document_count"] == 0
        doc = await repo.get("doc-sync-fail", owner_id="u-sync")
        assert doc.status.value == "failed"
        assert doc.error and "Simulated" not in doc.error
        await retrieval.cleanup()
        await db.close()

    @pytest.mark.asyncio
    async def test_reindex_sync_failure_restores_or_prevents_split_brain(
        self, tmp_path, monkeypatch
    ):
        """Reindex SQL sync failure compensates Chroma instead of leaving mismatched vectors."""
        from backend.core.database import DatabaseManager
        from backend.repositories.document_repository import DocumentRepository
        from backend.services.document_processor import DocumentProcessorService
        from backend.services.local_llm_service import LocalLLMService
        from backend.services.retrieval_service import RetrievalService

        db = DatabaseManager(
            database_url=f"sqlite+aiosqlite:///{tmp_path / 'reindex_mf01.db'}"
        )
        await db.initialize()
        repo = DocumentRepository(db)
        retrieval = RetrievalService(
            collection_name="mf01_reindex",
            persist_directory=str(tmp_path / "vecs"),
            require_real_embeddings=False,
        )
        await retrieval.initialize()
        processor = DocumentProcessorService(repo, retrieval, LocalLLMService())

        src = tmp_path / "orig.txt"
        src.write_text("Original alpha clause.", encoding="utf-8")
        await repo.create(
            document_id="doc-reidx-fail",
            owner_id="u-reidx",
            filename="orig.txt",
            size_bytes=src.stat().st_size,
            checksum="xyz",
            storage_path=str(src),
        )
        await processor.process_document(
            document_id="doc-reidx-fail",
            owner_id="u-reidx",
            file_path=str(src),
            options={"enhance_with_ai": False},
            filename="orig.txt",
        )

        # The store refuses this metadata key, but only after the old vectors went.
        refused = await processor.reindex_document(
            document_id="doc-reidx-fail",
            owner_id="u-reidx",
            content="Completely new replacement omega text.",
            metadata={"chroma:document": "x"},
        )
        assert refused["success"] is False
        kept = await retrieval.retrieve(
            "Original alpha clause", owner_id="u-reidx", document_ids=["doc-reidx-fail"]
        )
        assert any("Original alpha clause" in r.content for r in kept.results)

        async def broken_sync(*args, **kwargs):
            raise RuntimeError("Simulated SQL reindex failure")

        monkeypatch.setattr(repo, "sync_chunks", broken_sync)
        with pytest.raises(RuntimeError, match="Simulated SQL reindex failure"):
            await processor.reindex_document(
                document_id="doc-reidx-fail",
                owner_id="u-reidx",
                content="Completely new replacement omega text.",
            )

        res = await retrieval.retrieve(
            "Original alpha clause", owner_id="u-reidx", document_ids=["doc-reidx-fail"]
        )
        assert any("Original alpha clause" in r.content for r in res.results)
        assert not any("omega" in r.content for r in res.results)

        # If the old text can't be embedded either, what is stored stays put.
        async def cannot_embed(_texts):
            raise RuntimeError("Simulated embedding failure")

        with monkeypatch.context() as patch:
            patch.setattr(retrieval.embedding_service, "embed_texts", cannot_embed)
            await processor._compensate_reindex_vectors(
                document_id="doc-reidx-fail",
                owner_id="u-reidx",
                prior_chunks=await repo.get_chunks("doc-reidx-fail", owner_id=ANY_OWNER),
                filename="orig.txt",
            )
        assert (await retrieval.vector_store.get_stats())["document_count"] == 1

        # Deleted meanwhile: restoring would bring the text back with no owner row.
        async def delete_then_fail(*_args, **_kwargs):
            await repo.delete("doc-reidx-fail", owner_id="u-reidx")
            raise RuntimeError("Simulated SQL reindex failure")

        monkeypatch.setattr(repo, "sync_chunks", delete_then_fail)
        with pytest.raises(RuntimeError, match="Simulated SQL reindex failure"):
            await processor.reindex_document(
                document_id="doc-reidx-fail", owner_id="u-reidx"
            )
        assert (await retrieval.vector_store.get_stats())["document_count"] == 0
        await retrieval.cleanup()
        await db.close()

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
    async def test_llm_recovers_on_enrichment_after_cooldown(self, tmp_path, monkeypatch):
        """DocumentProcessorService._enrich recovers after transient Ollama outage once cooldown passes."""
        from types import SimpleNamespace

        from backend.core.database import DatabaseManager
        from backend.repositories.document_repository import DocumentRepository
        from backend.services.document_processor import DocumentProcessorService
        from backend.services.local_llm_service import LocalLLMService
        from backend.services.retrieval_service import RetrievalService

        db = DatabaseManager(database_url=f"sqlite+aiosqlite:///{tmp_path / 'sf03.db'}")
        await db.initialize()
        repo = DocumentRepository(db)
        retrieval = RetrievalService(
            collection_name="sf03_recover",
            persist_directory=str(tmp_path / "vecs"),
            require_real_embeddings=False,
        )
        await retrieval.initialize()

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
        processor = DocumentProcessorService(repo, retrieval, llm)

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
        await retrieval.cleanup()
        await db.close()

    @pytest.mark.asyncio
    async def test_vector_store_chromadb_handles_over_500_doc_ids_and_owner_filter(
        self, tmp_path
    ):
        """VectorStoreService batches >500 document_ids and filters owner_id consistently in Chroma."""
        from backend.services.vector_store_service import (
            RetrievalScope,
            VectorDocument,
            VectorStoreService,
        )

        store = VectorStoreService(
            collection_name="sf04_chroma_scope", persist_directory=str(tmp_path / "vecs")
        )
        await store.initialize()
        docs = [
            VectorDocument(
                chunk_id=f"d-{i}_c0",
                document_id=f"d-{i}",
                content=f"Document {i}",
                embedding=[1.0, i / 505],  # d-0 is the closest to the query
                metadata={"owner_id": "owner-a"}
                if i != 0
                else {},  # d-0 legacy ownerless
            )
            for i in range(505)
        ] + [
            VectorDocument(
                chunk_id="foreign_c0",
                document_id="d-foreign",
                content="Foreign doc",
                embedding=[1.0, 0.0],
                metadata={"owner_id": "owner-b"},
            )
        ]
        await store.add_documents(docs)

        # >500 document IDs should include d-0 (legacy ownerless) and exclude d-foreign!
        ids_505 = [f"d-{i}" for i in range(505)]
        hits = await store.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(owner_id="owner-a", document_ids=ids_505),
        )
        assert hits
        assert all(h.document_id in set(ids_505) for h in hits)
        assert all(h.document_id != "d-foreign" for h in hits)

        # Legacy doc d-0 should be found specifically even among 505 IDs
        legacy_hits = await store.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(
                owner_id="owner-a",
                document_ids=["d-0"] + [f"d-{i}" for i in range(1, 505)],
            ),
        )
        assert any(h.document_id == "d-0" for h in legacy_hits)

        # Calling search directly with 1..500 doc_ids MUST still enforce owner_id post-filter against foreign mismatch
        mismatch = await store.search(
            [1.0, 0.0],
            top_k=5,
            scope=RetrievalScope(owner_id="owner-a", document_ids=["d-foreign"]),
        )
        assert mismatch == []
        await store.cleanup()
