"""What the user and the operator are told when the search index fails."""

import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from backend.core.database import DatabaseManager
from backend.repositories.document_repository import ANY_OWNER, DocumentRepository
from backend.services.document_processor import DocumentProcessorService
from backend.services.local_llm_service import LocalLLMService
from backend.services.retrieval_service import RetrievalService
from backend.services.vector_store_service import VectorStoreService
from backend.utils.exceptions import AppError, ProcessingError

OWNER = "owner"
TEXT = "The zebra lease ends on 4 March 2027. Rent is 900 dollars a month."


def _use_dimension(retrieval, dimension, model_name="another-model"):
    """Make a service embed like a real model with vectors of this size."""
    import numpy as np

    embedder = retrieval.embedding_service

    def encode(texts, **_):
        one = isinstance(texts, str)
        return np.ones(dimension if one else (len(texts), dimension))

    async def load():
        embedder.model = SimpleNamespace(encode=encode)
        embedder.model_name = model_name
        embedder._dimension = dimension
        embedder.is_initialized = True

    embedder._load = load


@asynccontextmanager
async def _services(tmp_path, dimension=None):
    """A processor over its own database and Chroma folder."""
    db = DatabaseManager(database_url=f"sqlite+aiosqlite:///{tmp_path / 'docs.db'}")
    await db.initialize()
    retrieval = RetrievalService(
        collection_name="index_failures",
        persist_directory=str(tmp_path / "vectors"),
        require_real_embeddings=False,
    )
    if dimension:
        _use_dimension(retrieval, dimension)
    await retrieval.initialize()
    processor = DocumentProcessorService(
        DocumentRepository(db), retrieval, LocalLLMService()
    )
    try:
        yield processor
    finally:
        await retrieval.cleanup()
        await db.close()


async def _add(processor, tmp_path, document_id="doc", text=TEXT):
    """Upload and process one text file, returning its path."""
    path = tmp_path / f"{document_id}.txt"
    path.write_text(text, encoding="utf-8")
    await processor.repository.create(
        document_id=document_id,
        owner_id=OWNER,
        filename=path.name,
        size_bytes=path.stat().st_size,
        checksum="0",
        storage_path=str(path),
    )
    await processor.process_document(
        document_id=document_id,
        owner_id=OWNER,
        file_path=str(path),
        options={"enhance_with_ai": False},
        filename=path.name,
    )
    return path


async def _vector_count(processor):
    stats = await processor.retrieval_service.vector_store.get_stats()
    return stats["document_count"]


def _left_behind(caplog):
    """The ids of documents logged as still having text in the index."""
    return [
        r.extra_fields["document_id"]
        for r in caplog.records
        if "still in the index" in r.getMessage()
    ]


class TestOpeningTheStore:
    @pytest.mark.asyncio
    async def test_a_store_that_cannot_be_opened_stops_startup(self, tmp_path):
        """An empty replacement would lose every upload at the next restart."""
        folder = tmp_path / "vectors"
        folder.mkdir()
        (folder / "chroma.sqlite3").write_bytes(b"not a database" * 100)

        store = VectorStoreService(persist_directory=str(folder))
        with pytest.raises(RuntimeError) as excinfo:
            await store.initialize()

        message = str(excinfo.value)
        assert str(folder) in message
        assert "backup" in message and "move the folder" in message
        assert "index" in message
        assert store.is_initialized is False

    @pytest.mark.asyncio
    async def test_a_store_kept_in_memory_says_so(self, tmp_path, monkeypatch):
        import backend.services.vector_store_service as module

        chosen = VectorStoreService(collection_name="kept_in_memory")
        await chosen.initialize()
        assert "restart" in chosen.degraded_reason

        monkeypatch.setattr(module, "CHROMADB_AVAILABLE", False)
        missing = VectorStoreService(persist_directory=str(tmp_path))
        await missing.initialize()
        assert "chromadb is not installed" in missing.degraded_reason
        assert (await missing.get_stats())["backend"] == "in_memory"

    @pytest.mark.asyncio
    async def test_a_healthy_store_is_not_degraded(self, tmp_path):
        async with _services(tmp_path) as processor:
            await _add(processor, tmp_path)
            store = processor.retrieval_service.vector_store
            assert store.degraded_reason is None

    def test_health_reports_a_degraded_store(self, client, app, monkeypatch):
        store = app.state.container.retrieval_service.vector_store
        healthy = client.get("/api/health").json()["components"]["vector_store"]
        assert healthy["status"] == "ok"

        monkeypatch.setattr(store, "degraded_reason", "Index your documents again.")
        body = client.get("/api/health").json()
        assert body["components"]["vector_store"]["status"] == "degraded"
        assert (
            "Index your documents again." in body["components"]["vector_store"]["detail"]
        )
        assert body["status"] == "degraded"


class TestVectorsFromAnotherModel:
    @pytest.mark.asyncio
    async def test_the_reason_lasts_until_the_documents_are_indexed_again(self, tmp_path):
        async with _services(tmp_path) as processor:
            await _add(processor, tmp_path, "first")
            await _add(processor, tmp_path, "second")

        async with _services(tmp_path, dimension=384) as processor:
            store = processor.retrieval_service.vector_store
            assert "again" in store.degraded_reason

            await processor.reindex_document("first", OWNER)
            assert store.degraded_reason, "the second document is still the old kind"
            assert await processor.delete_document("second", OWNER)
            assert store.degraded_reason is None

    @pytest.mark.asyncio
    async def test_another_model_of_the_same_size_is_noticed(self, tmp_path):
        async with _services(tmp_path, dimension=384) as processor:
            await _add(processor, tmp_path)
            assert processor.retrieval_service.vector_store.degraded_reason is None

        retrieval = RetrievalService(
            collection_name="index_failures",
            persist_directory=str(tmp_path / "vectors"),
            require_real_embeddings=False,
        )
        _use_dimension(retrieval, 384, model_name="a-third-model")
        await retrieval.initialize()
        assert "again" in retrieval.vector_store.degraded_reason
        await retrieval.cleanup()

    @pytest.mark.asyncio
    async def test_vectors_of_another_size_give_a_clear_error(self, tmp_path):
        async with _services(tmp_path) as processor:
            await _add(processor, tmp_path)

        async with _services(tmp_path, dimension=768) as processor:
            retrieval = processor.retrieval_service
            assert "EMBEDDING_MODEL" in retrieval.vector_store.degraded_reason

            with pytest.raises(AppError, match="EMBEDDING_MODEL"):
                await retrieval.retrieve("zebra lease", owner_id=OWNER)

            await _add(processor, tmp_path, "new")
            new = await processor.repository.get("new", owner_id=ANY_OWNER)
            assert new.status.value == "failed"
            assert "EMBEDDING_MODEL" in new.error

            # Indexing again cannot work either, so it must not cost the old vectors.
            result = await processor.reindex_document("doc", OWNER)
            assert result["success"] is False
            assert "EMBEDDING_MODEL" in result["error"]
            assert await _vector_count(processor) == 1
            old = await processor.repository.get("doc", owner_id=ANY_OWNER)
            assert old.status.value == "completed"

        async with _services(tmp_path) as processor:
            found = await processor.retrieval_service.retrieve(
                "zebra lease", owner_id=OWNER
            )
            assert found.results, "setting the model back restores search"


class TestFailedReindex:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("sync_fails", [False, True])
    async def test_a_document_without_vectors_does_not_stay_completed(
        self, tmp_path, monkeypatch, sync_fails
    ):
        async with _services(tmp_path) as processor:
            await _add(processor, tmp_path)
            store = processor.retrieval_service.vector_store
            real_add = store.add_documents
            broken = {"add": not sync_fails}

            async def add(documents):
                if broken["add"]:
                    raise RuntimeError("database or disk is full")
                return await real_add(documents)

            async def sync(*_args, **_kwargs):
                broken["add"] = True
                raise RuntimeError("database is locked")

            with monkeypatch.context() as patch:
                patch.setattr(store, "add_documents", add)
                if sync_fails:
                    patch.setattr(processor.repository, "sync_chunks", sync)
                    with pytest.raises(RuntimeError, match="locked"):
                        await processor.reindex_document("doc", OWNER, content="Omega.")
                else:
                    result = await processor.reindex_document("doc", OWNER)
                    assert result["success"] is False
                    assert "Index it again" in result["error"]

            document = await processor.repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "failed"
            assert "Index it again" in document.error
            assert document.chunk_count == await _vector_count(processor) == 0

            # The advice works.
            assert (await processor.reindex_document("doc", OWNER))["success"]
            document = await processor.repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "completed"
            assert document.chunk_count == await _vector_count(processor) == 1

    @pytest.mark.asyncio
    async def test_a_delete_that_fails_during_the_restore_is_not_ignored(
        self, tmp_path, monkeypatch
    ):
        """Chroma skips ids it already has, so the restore would change nothing."""
        async with _services(tmp_path) as processor:
            await _add(processor, tmp_path)
            store = processor.retrieval_service.vector_store

            async def cannot_delete(_document_id):
                raise RuntimeError("database is locked")

            async def cannot_sync(*_args, **_kwargs):
                monkeypatch.setattr(store, "delete_document", cannot_delete)
                raise RuntimeError("sync failed")

            monkeypatch.setattr(processor.repository, "sync_chunks", cannot_sync)
            with pytest.raises(RuntimeError, match="sync failed"):
                await processor.reindex_document("doc", OWNER, content="Omega text.")

            document = await processor.repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "failed"
            assert "Index it again" in document.error


class TestVectorsLeftBehind:
    """Nobody can ask for these again, so one failed delete is worth a retry."""

    @staticmethod
    def _flaky_delete(monkeypatch, store, failures):
        real = store.delete_document
        calls = []

        async def delete(document_id):
            calls.append(document_id)
            if len(calls) <= failures:
                raise RuntimeError("database is locked")
            return await real(document_id)

        monkeypatch.setattr(store, "delete_document", delete)
        return calls

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["aborted", "failed", "interrupted"])
    async def test_the_delete_is_retried_once(self, tmp_path, monkeypatch, caplog, path):
        async with _services(tmp_path) as processor:
            source = await _add(processor, tmp_path)
            assert await _vector_count(processor) == 1
            store = processor.retrieval_service.vector_store

            async def clean_up():
                if path == "aborted":
                    await processor._cleanup_aborted(
                        "doc", str(source), cleanup_vectors=True
                    )
                elif path == "failed":
                    await processor.process_document(
                        document_id="doc",
                        owner_id=OWNER,
                        file_path=str(tmp_path / "missing.txt"),
                        options={"enhance_with_ai": False},
                        filename="missing.txt",
                    )
                else:

                    async def one_interrupted():
                        return [("doc", None)]

                    monkeypatch.setattr(
                        processor.repository, "fail_interrupted", one_interrupted
                    )
                    await processor.fail_interrupted()

            with monkeypatch.context() as patch:
                calls = self._flaky_delete(patch, store, failures=2)
                with caplog.at_level(logging.ERROR):
                    await clean_up()
                assert calls == ["doc", "doc"]
            assert await _vector_count(processor) == 1
            assert _left_behind(caplog) == ["doc"]

            caplog.clear()
            with monkeypatch.context() as patch:
                self._flaky_delete(patch, store, failures=1)
                await clean_up()
            assert await _vector_count(processor) == 0
            assert not _left_behind(caplog)


class TestDeletingTheOriginalFile:
    @pytest.mark.asyncio
    async def test_the_document_stays_until_its_file_is_gone(self, tmp_path, monkeypatch):
        import backend.services.document_processor as module

        async with _services(tmp_path) as processor:
            source = await _add(processor, tmp_path)

            def denied(path):
                raise PermissionError(13, "Permission denied", path)

            with monkeypatch.context() as patch:
                patch.setattr(module.os, "remove", denied)
                with pytest.raises(ProcessingError) as excinfo:
                    await processor.delete_document("doc", OWNER)
            assert str(tmp_path) not in str(excinfo.value)
            assert source.exists()

            kept = await processor.repository.get("doc", owner_id=ANY_OWNER)
            assert kept.status.value == "failed"
            assert kept.error == module.DELETE_UNFINISHED

            assert await processor.delete_document("doc", OWNER) is True
            assert not source.exists()
            assert await processor.repository.get("doc", owner_id=ANY_OWNER) is None

    @pytest.mark.asyncio
    async def test_a_file_that_is_already_gone_is_fine(self, tmp_path):
        async with _services(tmp_path) as processor:
            (await _add(processor, tmp_path)).unlink()
            assert await processor.delete_document("doc", OWNER) is True


class TestModelAnalysisOfTheWrongShape:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "summary", [["A", "list"], {"text": "a dict"}, 7, True, None, "  "]
    )
    async def test_a_summary_that_is_not_text_counts_as_missing(self, tmp_path, summary):
        async with _services(tmp_path) as processor:
            analysis = await self._enrich(processor, {"summary": summary})
            assert analysis["summary_source"] in ("extractive", "verbatim")
            assert "zebra" in analysis["summary"]

    @pytest.mark.asyncio
    async def test_other_fields_of_the_wrong_type_are_dropped(self, tmp_path):
        async with _services(tmp_path) as processor:
            analysis = await self._enrich(
                processor,
                {
                    "summary": "A lease.",
                    "key_points": "not a list",
                    "action_items": ["Renew", {"a": 1}, None, "Pay"],
                    "confidence": float("nan"),
                    "document_type": ["lease"],
                    "sentiment": None,
                },
            )
            assert analysis["summary"] == "A lease."
            assert analysis["summary_source"] == "llm"
            assert analysis["key_points"] == []
            assert analysis["action_items"] == ["Renew", "Pay"]
            assert analysis["confidence"] is None
            assert "document_type" not in analysis
            assert "sentiment" not in analysis

    @staticmethod
    async def _enrich(processor, answer):
        async def enhance(_text, _metadata):
            return {"enrichment": "completed", "enhanced_text": "x", **answer}

        processor.llm_service = SimpleNamespace(
            is_available=True, is_initialized=True, enhance_document_data=enhance
        )
        return await processor._enrich(TEXT, {}, {})


class TestSourcesMatchThePrompt:
    @pytest.mark.asyncio
    async def test_only_passages_in_the_context_count_as_sources(self, tmp_path):
        async with _services(tmp_path) as processor:
            clauses = [
                f"Clause {i} of the zebra lease covers rent item {i}. " + "Detail. " * 90
                for i in range(12)
            ]
            await _add(processor, tmp_path, text="\n\n".join(clauses))
            found = await processor.retrieval_service.retrieve(
                "zebra lease rent", top_k=8, owner_id=OWNER
            )

        in_context = found.combined_context.count("[Source ")
        assert 0 < in_context < 8
        assert found.context_results == found.results[:in_context]
        # Search shows every match; only an answer is limited by the prompt.
        assert len(found.results) == 8
