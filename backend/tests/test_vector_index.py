"""Search over the vectors kept in the database."""

import asyncio
import sqlite3

import numpy as np
import pytest

from backend.repositories.document_repository import ANY_OWNER
from backend.services import retrieval_service, vector_index

MODEL = "model-a"


def _chunks(document_id, texts):
    return [
        {"id": f"{document_id}_chunk_{i}", "chunk_index": i, "content": text}
        for i, text in enumerate(texts)
    ]


async def _store(library, document_id, texts, rows, owner_id="owner"):
    """Store chunks with these vectors, for a new or an existing document."""
    repository = library.repository
    if not await repository.get(document_id, owner_id=ANY_OWNER):
        await repository.create(
            document_id=document_id,
            owner_id=owner_id,
            filename=f"{document_id}.txt",
            size_bytes=1,
            checksum="0",
        )
    rows = np.asarray(rows, dtype="<f4")
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    return await repository.save_index(
        document_id,
        owner_id,
        _chunks(document_id, texts),
        model=MODEL,
        embeddings=rows.tobytes(),
    )


def _count_reads(library, monkeypatch):
    """Records each document whose vectors are read from the database."""
    read, reads = library.repository.get_embeddings, []

    async def counting(document_id):
        reads.append(document_id)
        return await read(document_id)

    monkeypatch.setattr(library.repository, "get_embeddings", counting)
    return reads


class TestCompleteness:
    async def test_the_closest_chunk_is_always_found(self, open_library, monkeypatch):
        """Issue 99: one note beside a manual of 3,000 chunks that are all alike."""
        async with open_library(model=MODEL) as library:
            random = np.random.default_rng(99)
            manual = np.tile(random.standard_normal(384), (3000, 1))
            await _store(library, "manual", ["Page."] * 3000, manual)

            missed = 0
            for _ in range(20):
                note = random.standard_normal(384)
                await _store(library, "note", ["The note."], [note])
                question = note + 0.05 * random.standard_normal(384)
                monkeypatch.setattr(
                    library.retrieval.embedding_service.model,
                    "encode",
                    lambda texts, question=question, **_: np.array([question]),
                )
                library.retrieval.embedding_service.cache.clear()
                best = await library.index.search("?", owner_id="owner", top_k=20)
                missed += best[0].document_id != "note"
            assert missed == 0

    async def test_a_document_of_35000_chunks(self, open_library, monkeypatch):
        async with open_library(model=MODEL, dimension=8) as library:
            rows = np.random.default_rng(1).standard_normal((35_000, 8))
            texts = [f"Chunk {i}." for i in range(len(rows))]
            monkeypatch.setattr(
                library.retrieval.embedding_service.model,
                "encode",
                lambda texts, **_: rows[-1:],
            )
            for word in ("first", "second"):
                texts[-1] = f"The {word} last chunk."
                saved = await _store(library, "big", texts, rows)
                assert saved.chunk_count == len(rows)
                found = await library.index.search("?", owner_id="owner", top_k=200)
                assert len(found) == 200
                assert found[0].content == f"The {word} last chunk."

            assert await library.processor.delete_document("big", "owner")
            assert await library.index.search("?", owner_id="owner") == []
            assert (await library.index.get_stats())["document_count"] == 0

    async def test_scores_are_cosine_similarities(self, open_library, monkeypatch):
        async with open_library(model=MODEL, dimension=3) as library:
            await _store(library, "a", ["far", "same"], [[0, 1, 0], [2, 0, 0]])
            await _store(library, "b", ["between"], [[1, 1, 0]])
            monkeypatch.setattr(
                library.retrieval.embedding_service.model,
                "encode",
                lambda texts, **_: np.array([[5.0, 0, 0]]),
            )
            found = await library.index.search("?", owner_id="owner", top_k=3)
        assert [r.content for r in found] == ["same", "between", "far"]
        assert [r.score for r in found] == pytest.approx([1, 0.5**0.5, 0], abs=1e-6)
        assert found[1].chunk_id == "b_chunk_0"


class TestScope:
    @pytest.mark.parametrize("model", [None, MODEL])
    async def test_only_the_users_own_documents_are_compared(
        self, open_library, monkeypatch, model
    ):
        compared = []
        closest = vector_index._closest

        def spy(matrices, *args):
            compared.extend(matrix.document_id for matrix in matrices)
            return closest(matrices, *args)

        monkeypatch.setattr(vector_index, "_closest", spy)
        async with open_library(model=model) as library:
            await library.add("mine", "Zebra lease.")
            await library.add("mine-too", "Zebra invoice.")
            await library.add("theirs", "Zebra lease.", owner_id="other")

            assert await library.find("zebra lease") == ["mine", "mine-too"]
            assert await library.find("zebra lease", document_ids=["mine-too"]) == [
                "mine-too"
            ]
            assert set(compared) == {"mine", "mine-too"}

            for nothing in ([], ["theirs"], ["missing"]):
                assert await library.find("zebra lease", document_ids=nothing) == []
            # No user has this id; it must not mean "everyone".
            assert await library.find("zebra lease", owner_id=None) == []
            assert "theirs" not in compared


class TestChangesDuringASearch:
    @pytest.mark.parametrize("model", [None, MODEL])
    async def test_a_score_never_meets_text_it_was_not_made_from(
        self, open_library, monkeypatch, model
    ):
        async with open_library(model=model) as library:
            await library.add("doc", "Zebra lease terms.")
            await library.add("other", "Zebra invoice.")
            read, changes = library.repository.get_passages, []

            async def changed_first(*args, **kwargs):
                if not changes:
                    changes.append("reindexed")
                    done = await library.processor.reindex_document(
                        "doc", "owner", content="Walrus holiday. Zebra."
                    )
                    assert done["success"]
                return await read(*args, **kwargs)

            monkeypatch.setattr(library.repository, "get_passages", changed_first)
            found = await library.index.search("zebra lease terms", owner_id="owner")
            assert changes

            monkeypatch.undo()
            again = await library.index.search("zebra lease terms", owner_id="owner")
            assert [(r.content, r.score) for r in found] == [
                (r.content, r.score) for r in again
            ]
            assert "Walrus" in " ".join(r.content for r in found)

    async def test_a_document_that_keeps_changing_is_left_out(
        self, open_library, monkeypatch
    ):
        async with open_library(model=MODEL) as library:
            await library.add("doc", "Zebra lease terms.")
            await library.add("other", "Zebra invoice.")
            read, tries = library.repository.get_passages, []

            async def changed_first(*args, **kwargs):
                tries.append(1)
                await library.processor.reindex_document("doc", "owner")
                return await read(*args, **kwargs)

            monkeypatch.setattr(library.repository, "get_passages", changed_first)
            assert await library.find("zebra") == ["other"]
            assert len(tries) == 3

    async def test_a_deleted_document_does_not_come_back(self, open_library, monkeypatch):
        async with open_library(model=MODEL) as library:
            await library.add("doc", "Zebra lease terms.")
            await library.add("other", "Zebra invoice.")
            assert len(await library.find("zebra")) == 2, "both are in memory"
            read = library.repository.get_passages

            async def deleted_first(*args, **kwargs):
                await library.processor.delete_document("doc", "owner")
                return await read(*args, **kwargs)

            monkeypatch.setattr(library.repository, "get_passages", deleted_first)
            assert await library.find("zebra") == ["other"]


class TestMemory:
    async def test_only_what_changed_is_read_again(self, open_library, monkeypatch):
        async with open_library(model=MODEL) as library:
            for name in ("a", "b"):
                await library.add(name)
            reads = _count_reads(library, monkeypatch)

            await library.find("zebra")
            assert sorted(reads) == ["a", "b"]
            await library.find("lease")
            await library.add("c")
            await library.find("zebra")
            assert reads[2:] == ["c"]
            await library.processor.reindex_document("a", "owner")
            await library.find("zebra")
            assert reads[3:] == ["a"]

    @pytest.mark.parametrize("model", [None, MODEL])
    async def test_loading_a_large_document_only_delays_its_own_searches(
        self, open_library, monkeypatch, model
    ):
        async with open_library(model=model) as library:
            await library.add("large")
            await library.add("small", owner_id="other")
            method = "get_embeddings" if model else "get_chunk_texts"
            read, reads = getattr(library.repository, method), []
            loading, finish = asyncio.Event(), asyncio.Event()

            async def slow(document_id):
                reads.append(document_id)
                if document_id == "large":
                    loading.set()
                    await finish.wait()
                return await read(document_id)

            monkeypatch.setattr(library.repository, method, slow)
            searches = [asyncio.create_task(library.find("zebra")) for _ in range(2)]
            await loading.wait()
            other = library.find("zebra", owner_id="other")
            assert await asyncio.wait_for(other, timeout=5) == ["small"]
            finish.set()
            assert await asyncio.gather(*searches) == [["large"], ["large"]]
            assert reads == ["large", "small"], "each is read once"

    async def test_the_least_recently_used_vectors_make_room(
        self, open_library, monkeypatch
    ):
        one = 384 * 4  # bytes for a document of one chunk
        monkeypatch.setattr(vector_index, "CACHE_BYTES", 2 * one)
        async with open_library(model=MODEL) as library:
            for name in ("a", "b", "c"):
                await library.add(name)
            # More than fits, and still complete.
            assert sorted(await library.find("zebra")) == ["a", "b", "c"]
            assert library.index._cached_bytes == 2 * one

            await library.find("zebra", document_ids=["a"])
            await library.find("zebra", document_ids=["b"])
            await library.find("zebra", document_ids=["a"])
            reads = _count_reads(library, monkeypatch)
            await library.find("zebra", document_ids=["c"])
            await library.find("zebra", document_ids=["a"])
            assert reads == ["c"], "b was used least recently"
            await library.processor.reindex_document("a", "owner")
            await library.find("zebra", document_ids=["a"])
            assert library.index._cached_bytes == 2 * one


class TestAnotherModel:
    @pytest.mark.parametrize("before", [None, "model-b"])
    async def test_documents_get_vectors_from_the_model_in_use(
        self, open_library, before
    ):
        async with open_library(model=before) as library:
            await library.add("doc")
            await library.add("other", "Walrus holiday.")
            assert await library.find("zebra lease") == ["doc"]

        async with open_library(model=MODEL) as library:
            # Not compared: the numbers of two models have nothing in common.
            assert (await library.index.get_stats())["documents_waiting"] == 2
            assert await library.index.search("zebra lease", owner_id="owner") == []

            library.retrieval.start_embedding_missing()
            await library.retrieval._embed_missing_task

            assert (await library.index.get_stats())["documents_waiting"] == 0
            assert (await library.find("zebra lease"))[0] == "doc"
            document = await library.repository.get("doc", owner_id="owner")
            assert document.embeddings_are_real is True

    async def test_without_the_model_its_vectors_are_kept(self, open_library):
        async with open_library(model=MODEL) as library:
            await library.add("doc")

        async with open_library(model=None) as library:
            library.retrieval.start_embedding_missing()
            await library.retrieval._embed_missing_task
            assert await library.find("zebra lease") == ["doc"]
            assert (await library.index.get_stats())["documents_waiting"] == 0

        async with open_library(model=MODEL) as library:
            assert (await library.index.get_stats())["documents_waiting"] == 0
            assert await library.find("zebra lease") == ["doc"]

    async def test_one_failure_does_not_stop_the_others(
        self, open_library, monkeypatch, caplog
    ):
        async with open_library() as library:
            for name in ("a", "bad", "z"):
                await library.add(name, f"Zebra {name}.")

        async with open_library(model=MODEL) as library:
            embedder = library.retrieval.embedding_service
            embed = embedder.embed_texts

            async def fails_once(texts, **options):
                if texts == ["Zebra bad."]:
                    raise RuntimeError("out of memory")
                return await embed(texts, **options)

            monkeypatch.setattr(embedder, "embed_texts", fails_once)
            await library.index.embed_missing()
            assert sorted(await library.find("zebra")) == ["a", "z"]
            assert (await library.index.get_stats())["documents_waiting"] == 1
            assert "Could not prepare document bad" in caplog.text

    async def test_what_failed_is_tried_again_without_a_restart(
        self, open_library, monkeypatch, caplog
    ):
        """A database locked while the server starts must not hide documents."""
        monkeypatch.setattr(retrieval_service, "RETRY_SECONDS", 0.01)
        async with open_library() as library:
            await library.add("doc")

        async with open_library(model=MODEL) as library:
            save, failures = library.repository.save_embeddings, [1, 2]
            seen = []

            async def locked_twice(*args, **options):
                seen.append(library.retrieval.embed_missing_failed)
                if failures and failures.pop():
                    raise RuntimeError("database is locked")
                return await save(*args, **options)

            monkeypatch.setattr(library.repository, "save_embeddings", locked_twice)
            library.retrieval.start_embedding_missing()
            await asyncio.wait_for(library.retrieval._embed_missing_task, 10)

            assert seen == [False, True, True]
            assert library.retrieval.embed_missing_failed is False
            assert await library.find("zebra lease") == ["doc"]
            assert "Trying again in 0.02 seconds" in caplog.text

    async def test_a_search_says_how_many_of_the_users_documents_it_missed(
        self, open_library
    ):
        async def waiting(library, owner_id, document_ids=None):
            found = await library.retrieval.retrieve(
                "zebra", owner_id=owner_id, document_ids=document_ids
            )
            return found.documents_waiting

        async with open_library() as library:
            await library.add("old")
            await library.add("older")
            await library.add("theirs", owner_id="other")
            assert await waiting(library, "owner") == 0

        async with open_library(model=MODEL) as library:
            await library.add("new")
            assert await waiting(library, "owner") == 2
            assert await waiting(library, "owner", ["old", "new"]) == 1
            assert await waiting(library, "owner", ["new"]) == 0
            assert await waiting(library, "other") == 1
            assert await waiting(library, "nobody") == 0

            await library.index.embed_missing()
            assert await waiting(library, "owner") == 0

    def test_health_tells_a_running_preparation_from_a_failed_one(
        self, client, app, monkeypatch
    ):
        async def waiting(_model):
            return 120, 3

        container = app.state.container
        monkeypatch.setattr(container.document_repository, "index_totals", waiting)

        def detail():
            return client.get("/api/health").json()["components"]["vector_store"][
                "detail"
            ]

        assert "still being prepared" in detail()
        monkeypatch.setattr(container.retrieval_service, "embed_missing_failed", True)
        assert "failed" in detail() and "tried again" in detail()
        assert "still being prepared" not in detail()

    async def test_text_indexed_meanwhile_keeps_its_own_vectors(
        self, open_library, monkeypatch
    ):
        async with open_library() as library:
            await library.add("doc", "Zebra lease.")

        async with open_library(model=MODEL) as library:
            embedder = library.retrieval.embedding_service
            embed, once = embedder.embed_texts, []

            async def reindexed_first(texts, **options):
                if not once:
                    once.append(1)
                    await library.processor.reindex_document(
                        "doc", "owner", content="Walrus holiday."
                    )
                return await embed(texts, **options)

            monkeypatch.setattr(embedder, "embed_texts", reindexed_first)
            await library.index.embed_missing()
            assert await library.find("walrus") == ["doc"]
            assert await library.find("zebra lease", min_score=0.1) == []

    def test_health_says_how_many_documents_search_misses(self, client, app, monkeypatch):
        def component():
            body = client.get("/api/health").json()
            return body["status"], body["components"]["vector_store"]

        assert component()[1]["status"] == "ok"
        repository = app.state.container.document_repository

        async def waiting(_model):
            return 120, 3

        monkeypatch.setattr(repository, "index_totals", waiting)
        overall, index = component()
        assert index["status"] == overall == "degraded"
        assert "cannot find 3 document(s) yet" in index["detail"]

    def test_health_without_the_database(self, client, app, monkeypatch):
        async def broken():
            return False

        monkeypatch.setattr(app.state.container.db_manager, "health_check", broken)
        body = client.get("/api/health").json()
        assert body["status"] == "unhealthy"
        assert body["components"]["vector_store"]["status"] == "unavailable"


async def test_numbers_that_cannot_be_compared_are_refused(open_library, monkeypatch):
    async with open_library(model=MODEL) as library:
        await library.add("doc")
        library.retrieval.embedding_service.cache.clear()
        with monkeypatch.context() as patch:
            patch.setattr(
                library.retrieval.embedding_service.model,
                "encode",
                lambda texts, **_: np.full((len(texts), 384), np.nan),
            )
            result = await library.processor.reindex_document("doc", "owner")
            assert result["success"] is False
            assert "invalid numbers" in result["error"]
        library.retrieval.embedding_service.cache.clear()
        assert await library.find("zebra lease") == ["doc"]


async def test_a_long_document_is_embedded_in_parts(open_library, monkeypatch):
    """In one piece it would keep the model from every other request."""
    async with open_library(model=MODEL) as library:
        embeddings, sizes = library.retrieval.embedding_service, []
        embed_texts = embeddings.embed_texts

        async def counting(texts):
            sizes.append(len(texts))
            return await embed_texts(texts)

        monkeypatch.setattr(embeddings, "embed_texts", counting)
        vectors = await library.index.embed([f"Passage {i}." for i in range(300)])

    assert len(vectors) == sum(sizes) == 300
    assert max(sizes) <= 150


@pytest.mark.parametrize("model", [None, MODEL])
async def test_no_file_keeps_deleted_text(open_library, tmp_path, model):
    """Issue 97. Replaced text counts as deleted too."""

    def files_with(text):
        return [
            path.name
            for path in tmp_path.rglob("*")
            if path.is_file() and text.encode() in path.read_bytes()
        ]

    async with open_library(model=model):
        pass  # so that the connections below are not the ones of the migration
    long = "Ordinary filler sentence. " * 300
    async with open_library(model=model) as library:
        await library.add("keep", f"Kept clause. {long}")
        await library.add("gone", f"SECRET-ONE salary list. {long} SECRET-ONE")
        await library.add("changed", f"SECRET-TWO address. {long} SECRET-TWO")
        assert files_with("SECRET-ONE") and files_with("SECRET-TWO")
        await library.find("salary")

        assert await library.processor.delete_document("gone", "owner")
        (tmp_path / "changed.txt").unlink()
        await library.processor.reindex_document("changed", "owner", content="New text.")

        assert files_with("SECRET-ONE") == files_with("SECRET-TWO") == []
        assert "library.db" in files_with("Kept clause")
    assert files_with("SECRET-ONE") == files_with("SECRET-TWO") == []

    with sqlite3.connect(tmp_path / "library.db") as database:
        for query in (
            "SELECT id FROM documents ORDER BY 1",
            "SELECT DISTINCT document_id FROM document_chunks ORDER BY 1",
            "SELECT document_id FROM document_vectors ORDER BY 1",
        ):
            assert database.execute(query).fetchall() == [("changed",), ("keep",)]
