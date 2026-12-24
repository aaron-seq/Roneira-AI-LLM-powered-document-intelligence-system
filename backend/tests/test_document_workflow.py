"""End-to-end document workflow: upload, process, index, retrieve, delete.

This is the test that would have caught the two defects that made the product
not work: documents indexed at upload were invisible to search (separate
vector stores), and all document state vanished on restart (in-memory dict).
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from backend.repositories.document_repository import ANY_OWNER
from backend.services import document_processor


def _upload(client, headers, name, content, content_type="text/plain"):
    return client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": (name, content, content_type)},
    )


def _wait_for_terminal(client, headers, document_id, timeout=30.0):
    """Poll a document until it reaches a terminal state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/documents/{document_id}/status", headers=headers)
        assert response.status_code == 200, response.text
        body = response.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    pytest.fail(f"Document {document_id} did not finish within {timeout}s")


@pytest.fixture(scope="class")
def processed_document(client, auth_headers, request):
    """Upload a text document once and wait for it to finish processing."""
    content = (
        "ACME Corporation Quarterly Report\n\n"
        "Revenue for the quarter was 4.2 million dollars, up 18 percent "
        "year over year.\n\n"
        "Action items: renew the Contoso support contract before March 31.\n"
    ).encode("utf-8")

    response = _upload(client, auth_headers, "quarterly.txt", content)
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]
    return _wait_for_terminal(client, auth_headers, document_id)


class TestUploadAcceptance:
    def test_upload_returns_202_with_a_document_id(
        self, client, auth_headers, sample_text_bytes
    ):
        response = _upload(client, auth_headers, "report.txt", sample_text_bytes)
        assert response.status_code == 202
        body = response.json()
        assert body["document_id"]
        assert body["status"] == "queued"
        assert body["size_bytes"] == len(sample_text_bytes)

    def test_upload_records_a_checksum_of_the_bytes(
        self, client, auth_headers, sample_text_bytes
    ):
        """Provenance: the same file must always produce the same checksum."""
        import hashlib

        expected = hashlib.sha256(sample_text_bytes).hexdigest()
        response = _upload(client, auth_headers, "a.txt", sample_text_bytes)
        assert response.json()["checksum"] == expected

    def test_upload_detects_content_type_from_bytes(
        self, client, auth_headers, minimal_pdf_bytes
    ):
        response = _upload(
            client, auth_headers, "doc.pdf", minimal_pdf_bytes, "application/pdf"
        )
        assert response.status_code == 202
        assert response.json()["detected_type"] == "application/pdf"

    @pytest.mark.asyncio
    async def test_a_failed_insert_does_not_strand_the_stored_file(
        self, tmp_path, monkeypatch
    ):
        """#65: with no row pointing at it, nothing would ever delete the file."""
        import io
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from starlette.datastructures import UploadFile

        from backend.services.document_processor import DocumentProcessorService

        processor = DocumentProcessorService(
            repository=SimpleNamespace(
                create=AsyncMock(side_effect=RuntimeError("database is locked"))
            ),
            retrieval_service=SimpleNamespace(),
            llm_service=SimpleNamespace(),
        )
        stored = tmp_path / "stored.txt"
        monkeypatch.setattr(processor, "_storage_path", lambda *_: str(stored))

        with pytest.raises(RuntimeError, match="database is locked"):
            await processor.accept_upload(
                UploadFile(io.BytesIO(b"Quarterly report"), filename="a.txt"), "owner"
            )
        processor.repository.create.assert_awaited_once()
        assert not stored.exists()


class TestProcessingPipeline:
    def test_document_reaches_completed(self, processed_document):
        assert processed_document["status"] == "completed", processed_document
        assert processed_document["progress"] == 100

    def test_completed_document_reports_indexed_chunks(self, processed_document):
        """A completed document with zero chunks is not searchable."""
        assert processed_document["chunk_count"] > 0

    def test_completed_document_reports_word_count(self, processed_document):
        assert processed_document["word_count"] > 0

    def test_status_declares_whether_embeddings_are_real(self, processed_document):
        """The API must never hide that it indexed with placeholder vectors."""
        assert "embeddings_are_real" in processed_document

    def test_detail_endpoint_returns_the_extracted_text(
        self, client, auth_headers, processed_document
    ):
        response = client.get(
            f"/api/documents/{processed_document['document_id']}",
            headers=auth_headers,
        )
        assert response.status_code == 200
        text = response.json()["result"]["original_text"]
        assert "ACME Corporation" in text


class TestRetrievalSeesUploadedDocuments:
    """The upload pipeline and chat must share one index.

    When they did not, search returned zero results for every document the
    user had just uploaded, while the API reported success at every step.
    """

    def test_search_finds_the_uploaded_document(
        self, client, auth_headers, processed_document
    ):
        response = client.post(
            "/api/search",
            headers=auth_headers,
            json={"query": "quarterly revenue", "top_k": 5, "min_score": 0.0},
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert results, "search returned nothing for an indexed document"

        document_ids = {r["document_id"] for r in results}
        assert processed_document["document_id"] in document_ids

    def test_search_results_carry_citation_metadata(
        self, client, auth_headers, processed_document
    ):
        response = client.post(
            "/api/search",
            headers=auth_headers,
            json={"query": "revenue", "top_k": 3, "min_score": 0.0},
        )
        result = response.json()["results"][0]
        assert result["chunk_id"]
        assert result["content"]
        assert "filename" in result["metadata"]

    def test_search_scoped_to_a_document_excludes_others(
        self, client, auth_headers, processed_document
    ):
        wanted = processed_document["document_id"]
        other = _upload(client, auth_headers, "other.txt", b"Revenue fell by half.")
        other_id = other.json()["document_id"]
        _wait_for_terminal(client, auth_headers, other_id)

        def found(**scope):
            response = client.post(
                "/api/search",
                headers=auth_headers,
                json={"query": "revenue", "top_k": 10, "min_score": 0.0, **scope},
            )
            assert response.status_code == 200
            return {r["document_id"] for r in response.json()["results"]}

        assert found() >= {wanted, other_id}
        assert found(document_id=wanted) == {wanted}

    def test_rag_stats_report_the_populated_index(
        self, client, auth_headers, processed_document
    ):
        response = client.get("/api/rag/stats", headers=auth_headers)
        assert response.status_code == 200
        assert response.json()["vector_store"]["document_count"] > 0


class TestOwnershipIsolation:
    """One user must never see or search another user's documents."""

    def test_listing_excludes_another_users_documents(
        self, client, auth_headers, admin_headers, sample_text_bytes
    ):
        response = _upload(client, auth_headers, "private.txt", sample_text_bytes)
        document_id = response.json()["document_id"]
        _wait_for_terminal(client, auth_headers, document_id)

        listing = client.get("/api/documents", headers=admin_headers)
        assert listing.status_code == 200
        admin_ids = {d["document_id"] for d in listing.json()["documents"]}
        assert document_id not in admin_ids

    def test_status_of_another_users_document_is_404(
        self, client, auth_headers, admin_headers, sample_text_bytes
    ):
        """404 rather than 403: existence itself should not be confirmed."""
        response = _upload(client, auth_headers, "secret.txt", sample_text_bytes)
        document_id = response.json()["document_id"]

        probe = client.get(f"/api/documents/{document_id}/status", headers=admin_headers)
        assert probe.status_code == 404

    def test_cannot_delete_another_users_document(
        self, client, auth_headers, admin_headers, sample_text_bytes
    ):
        response = _upload(client, auth_headers, "mine.txt", sample_text_bytes)
        document_id = response.json()["document_id"]

        assert (
            client.delete(f"/api/documents/{document_id}", headers=admin_headers)
        ).status_code == 404
        # Still present for the real owner.
        assert (
            client.get(f"/api/documents/{document_id}/status", headers=auth_headers)
        ).status_code == 200

    def test_search_does_not_return_another_users_chunks(
        self, client, auth_headers, admin_headers
    ):
        content = b"Confidential Zephyr acquisition memorandum, price 90 million."
        response = _upload(client, auth_headers, "confidential.txt", content)
        _wait_for_terminal(client, auth_headers, response.json()["document_id"])

        leaked = client.post(
            "/api/search",
            headers=admin_headers,
            json={"query": "Zephyr acquisition", "top_k": 10, "min_score": 0.0},
        )
        assert leaked.status_code == 200
        owners = {r["document_id"] for r in leaked.json()["results"]}
        assert response.json()["document_id"] not in owners


class TestPagination:
    def test_total_counts_all_matches_not_just_the_page(
        self, client, auth_headers, sample_text_bytes
    ):
        for index in range(3):
            _upload(client, auth_headers, f"page-{index}.txt", sample_text_bytes)

        response = client.get("/api/documents?limit=1&offset=0", headers=auth_headers)
        assert response.status_code == 200
        body = response.json()
        assert len(body["documents"]) == 1
        assert body["total"] > 1, "total must count all documents, not the page"
        assert body["has_more"] is True

    def test_invalid_status_filter_is_a_400(self, client, auth_headers):
        response = client.get("/api/documents?status_filter=banana", headers=auth_headers)
        assert response.status_code == 400
        assert "banana" in response.json()["detail"]

    def test_limit_is_bounded(self, client, auth_headers):
        """An unbounded limit is a trivial way to exhaust the database."""
        assert (
            client.get("/api/documents?limit=5000", headers=auth_headers).status_code
            == 422
        )


class TestDeletion:
    def test_delete_removes_the_document_and_its_index_entries(
        self, client, auth_headers
    ):
        content = b"Ephemeral document about the Tyrell replicant program."
        response = _upload(client, auth_headers, "ephemeral.txt", content)
        document_id = response.json()["document_id"]
        _wait_for_terminal(client, auth_headers, document_id)

        assert (
            client.delete(f"/api/documents/{document_id}", headers=auth_headers)
        ).status_code == 200

        assert (
            client.get(f"/api/documents/{document_id}/status", headers=auth_headers)
        ).status_code == 404

        # The chunks must be gone from the index too, or deleted documents
        # keep answering questions.
        search = client.post(
            "/api/search",
            headers=auth_headers,
            json={"query": "Tyrell replicant program", "top_k": 10, "min_score": 0.0},
        )
        assert document_id not in {r["document_id"] for r in search.json()["results"]}

    def test_deleting_a_missing_document_is_404(self, client, auth_headers):
        response = client.delete(
            "/api/documents/00000000-0000-0000-0000-000000000000",
            headers=auth_headers,
        )
        assert response.status_code == 404


class TestSourceRetention:
    def test_original_file_can_be_downloaded_back(
        self, client, auth_headers, sample_text_bytes
    ):
        """Citations are only verifiable if the source still exists."""
        response = _upload(client, auth_headers, "retained.txt", sample_text_bytes)
        document_id = response.json()["document_id"]
        _wait_for_terminal(client, auth_headers, document_id)

        download = client.get(
            f"/api/documents/{document_id}/source", headers=auth_headers
        )
        assert download.status_code == 200
        assert download.content == sample_text_bytes

    def test_source_download_requires_ownership(
        self, client, auth_headers, admin_headers, sample_text_bytes
    ):
        response = _upload(client, auth_headers, "owned.txt", sample_text_bytes)
        document_id = response.json()["document_id"]
        _wait_for_terminal(client, auth_headers, document_id)

        assert (
            client.get(f"/api/documents/{document_id}/source", headers=admin_headers)
        ).status_code == 404

    def test_source_is_served_as_an_attachment(
        self, client, auth_headers, sample_text_bytes
    ):
        """Inline rendering of user content would be stored XSS."""
        response = _upload(client, auth_headers, "inline.txt", sample_text_bytes)
        document_id = response.json()["document_id"]
        _wait_for_terminal(client, auth_headers, document_id)

        download = client.get(
            f"/api/documents/{document_id}/source", headers=auth_headers
        )
        assert "attachment" in download.headers["content-disposition"]


def _mint_headers(app, user_id: str) -> dict:
    token = app.state.container.auth_service.create_access_token(
        {"sub": user_id, "username": user_id, "roles": ["user"]}
    )
    return {"Authorization": f"Bearer {token}"}


async def _locked(*_args, **_kwargs):
    raise RuntimeError("database is locked")


async def _add_again(library):
    """A mark that a delete left behind would stop or fail this one."""
    await library.add()
    document = await library.repository.get("doc", owner_id="owner")
    assert document.status.value == "completed"
    assert await library.find("zebra") == ["doc"]


class TestMidFlightDeletion:
    """#65 / GAP-BE-007: deleting a document mid-processing leaves no orphans."""

    async def test_delete_mid_flight_aborts_processing_and_leaves_nothing(
        self, open_library, monkeypatch
    ):
        extracting, deleted = asyncio.Event(), asyncio.Event()

        async def slow_extract(_path: str):
            extracting.set()
            await deleted.wait()
            return "The zebra lease, deleted while it was read.", {"pages": 1}

        async with open_library() as library:
            with monkeypatch.context() as patch:
                patch.setattr(
                    "backend.services.document_processor.extract_text_from_file",
                    slow_extract,
                )
                processing = asyncio.create_task(library.add())
                await extracting.wait()
                assert await library.processor.delete_document("doc", "owner") is True
                deleted.set()
                source = await processing

            assert await library.repository.get("doc", owner_id=ANY_OWNER) is None
            chunks = await library.repository.get_chunks("doc", owner_id=ANY_OWNER)
            assert chunks == []
            assert not source.exists()
            await _add_again(library)

    def test_a_failed_delete_is_reported_and_can_be_retried(
        self, app, client, monkeypatch
    ):
        headers = _mint_headers(app, "failed_delete_user")
        doc_id = _upload(client, headers, "keep.txt", b"Zephyr clause.").json()[
            "document_id"
        ]
        _wait_for_terminal(client, headers, doc_id)

        def denied(path):
            raise PermissionError(13, "Permission denied", path)

        with monkeypatch.context() as patch:
            patch.setattr("backend.services.document_processor.os.remove", denied)
            failed = client.delete(f"/api/documents/{doc_id}", headers=headers)

        assert failed.status_code == 500
        assert "was not deleted" in failed.text
        assert "Permission" not in failed.text
        assert client.get(f"/api/documents/{doc_id}", headers=headers).status_code == 200
        retried = client.delete(f"/api/documents/{doc_id}", headers=headers)
        assert retried.status_code == 200

    @pytest.mark.parametrize("first_to_end", ["delete", "processing"])
    async def test_a_failed_delete_does_not_strand_the_document(
        self, open_library, monkeypatch, first_to_end
    ):
        """The task stops on seeing the delete, so nothing else would finish the row."""
        extracting, extract = asyncio.Event(), asyncio.Event()
        deleting, fail = asyncio.Event(), asyncio.Event()

        async def slow_extract(_path):
            extracting.set()
            await extract.wait()
            return "The zebra lease outlives its delete.", {"pages": 1}

        async def locked(*_args, **_kwargs):
            deleting.set()
            await fail.wait()
            raise RuntimeError("database is locked")

        async with open_library() as library:
            index = AsyncMock(side_effect=AssertionError("it had to stop before this"))
            with monkeypatch.context() as patch:
                patch.setattr(
                    "backend.services.document_processor.extract_text_from_file",
                    slow_extract,
                )
                patch.setattr(library.repository, "delete", locked)
                patch.setattr(library.retrieval, "prepare_index", index)
                processing = asyncio.create_task(library.add())
                await extracting.wait()
                removal = asyncio.create_task(
                    library.processor.delete_document("doc", "owner")
                )
                await deleting.wait()
                if first_to_end == "processing":
                    extract.set()
                    await processing
                fail.set()
                with pytest.raises(RuntimeError, match="database is locked"):
                    await removal
                extract.set()
                await processing

            index.assert_not_called()
            document = await library.repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "failed"
            assert "delete it again" in document.error
            assert await library.processor.delete_document("doc", "owner") is True
            await _add_again(library)

    @pytest.mark.parametrize("when", ["indexing", "saving", "finished"])
    async def test_a_half_finished_delete_never_leaves_a_completed_document(
        self, open_library, monkeypatch, when
    ):
        """Its original file is gone, and the user was told it was being deleted."""
        async with open_library() as library:
            processor, repository = library.processor, library.repository
            target, name = {
                "indexing": (library.retrieval, "prepare_index"),
                "saving": (repository, "save_index"),
                "finished": (processor, "process_document"),
            }[when]
            real = getattr(target, name)

            async def then_delete(*args, **kwargs):
                result = await real(*args, **kwargs)
                with pytest.raises(RuntimeError, match="database is locked"):
                    await processor.delete_document("doc", "owner")
                return result

            with monkeypatch.context() as patch:
                patch.setattr(repository, "delete", _locked)
                patch.setattr(target, name, then_delete)
                await library.add()

            document = await repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "failed"
            assert "delete it again" in document.error
            assert await processor.delete_document("doc", "owner") is True
            await _add_again(library)

    @pytest.mark.parametrize("step", ["enriching", "indexing", "saving"])
    async def test_deleting_during_any_later_step_leaves_nothing(
        self, client, app, tmp_path, monkeypatch, step
    ):
        """The step finishes after the delete, so it must not write anything."""
        processor = app.state.container.document_processor
        doc_id = f"doc-delete-while-{step}"
        source = tmp_path / "racing.txt"
        source.write_text("Transient document deleted while indexing.")
        await processor.repository.create(
            document_id=doc_id,
            owner_id="racing_owner",
            filename="racing.txt",
            size_bytes=42,
            checksum="abc123",
            storage_path=str(source),
        )

        target, name = {
            "enriching": (processor, "_enrich"),
            "indexing": (processor.retrieval_service, "prepare_index"),
            "saving": (processor.repository, "save_index"),
        }[step]
        real = getattr(target, name)
        deleted = []

        async def delete_first(*args, **kwargs):
            deleted.append(await processor.delete_document(doc_id, "racing_owner"))
            return await real(*args, **kwargs)

        monkeypatch.setattr(target, name, delete_first)

        async def reported_failed(*_args):
            raise AssertionError("a delete that worked must not look failed")

        monkeypatch.setattr(processor.repository, "mark_failed", reported_failed)
        await processor.process_document(
            document_id=doc_id,
            owner_id="racing_owner",
            file_path=str(source),
            options={"enhance_with_ai": False},
            filename="racing.txt",
        )

        assert deleted == [True]
        assert await processor.repository.get(doc_id, owner_id=ANY_OWNER) is None
        assert await processor.repository.get_chunks(doc_id, owner_id=ANY_OWNER) == []
        assert not source.exists()
        assert await processor.delete_document(doc_id, "racing_owner") is False
        index = processor.retrieval_service.vector_index
        assert await index.search("Transient document", owner_id="racing_owner") == []

    async def test_a_second_failed_delete_does_not_hide_the_first(
        self, open_library, monkeypatch
    ):
        """The first removed the file, so the document must not look complete."""
        trying, processed = asyncio.Event(), asyncio.Event()

        async def locked_after_processing(*_args, **_kwargs):
            trying.set()
            await processed.wait()
            raise RuntimeError("database is locked")

        async with open_library() as library:
            processor, repository = library.processor, library.repository
            save, second = repository.save_index, []

            async def save_between_deletes(*args, **kwargs):
                result = await save(*args, **kwargs)
                with pytest.raises(RuntimeError, match="database is locked"):
                    await processor.delete_document("doc", "owner")
                patch.setattr(repository, "delete", locked_after_processing)
                second.append(
                    asyncio.create_task(processor.delete_document("doc", "owner"))
                )
                await trying.wait()
                return result

            with monkeypatch.context() as patch:
                patch.setattr(repository, "delete", _locked)
                patch.setattr(repository, "save_index", save_between_deletes)
                await library.add()
                processed.set()
                with pytest.raises(RuntimeError, match="database is locked"):
                    await second[0]

            document = await repository.get("doc", owner_id=ANY_OWNER)
            assert document.status.value == "failed"
            assert "delete it again" in document.error
            assert await processor.delete_document("doc", "owner") is True
            await _add_again(library)

    async def test_a_reindex_during_a_delete_leaves_nothing(
        self, open_library, monkeypatch
    ):
        async with open_library() as library:
            await library.add()
            processor, repository = library.processor, library.repository
            delete_row, reindexing = repository.delete, []

            async def reindex_first(*args, **kwargs):
                task = asyncio.create_task(
                    processor.reindex_document("doc", "owner", content="New clause.")
                )
                reindexing.append(task)
                # It has to wait for the delete. If it did not, it would need a
                # few milliseconds, and find the document still there.
                await asyncio.wait({task}, timeout=0.2)
                return await delete_row(*args, **kwargs)

            monkeypatch.setattr(repository, "delete", reindex_first)
            assert await processor.delete_document("doc", "owner") is True
            assert await reindexing[0] is None

            assert await repository.get_chunk_texts("doc") == (None, [])
            assert await repository.get_chunks("doc", owner_id=ANY_OWNER) == []

    @pytest.mark.parametrize("change", ["mark_failed", "clear_storage_path"])
    async def test_a_document_deleted_mid_update_is_not_an_error(
        self, open_library, monkeypatch, change
    ):
        """These run in a background task, where nothing would catch it."""
        read = AsyncSession.get
        async with open_library() as library:
            await library.add()

            async def read_then_lose(session, *args, **kwargs):
                row = await read(session, *args, **kwargs)
                monkeypatch.setattr(AsyncSession, "get", read)
                await library.repository.delete("doc", owner_id=ANY_OWNER)
                return row

            # One statement does the update today. This is for a version that
            # reads the document first.
            monkeypatch.setattr(AsyncSession, "get", read_then_lose)
            arguments = ["doc", "reason"] if change == "mark_failed" else ["doc"]
            await getattr(library.repository, change)(*arguments)

            await library.repository.delete("doc", owner_id=ANY_OWNER)
            await getattr(library.repository, change)(*arguments)
            assert await library.repository.get("doc", owner_id=ANY_OWNER) is None

    async def test_a_document_is_not_left_processing_when_the_database_fails(
        self, open_library, monkeypatch
    ):
        monkeypatch.setattr(document_processor, "RETRY_DELAYS", (0, 0, 0))

        async with open_library() as library:
            get, mark_failed = library.repository.get, library.repository.mark_failed
            failures = {"get": 2, "mark_failed": 2}

            def locked(name, real):
                async def step(*args, **kwargs):
                    if failures[name]:
                        failures[name] -= 1
                        raise RuntimeError("database is locked")
                    return await real(*args, **kwargs)

                return step

            async def unreadable(_path):
                monkeypatch.setattr(library.repository, "get", locked("get", get))
                raise RuntimeError("database is locked")

            monkeypatch.setattr(
                library.repository, "mark_failed", locked("mark_failed", mark_failed)
            )
            monkeypatch.setattr(document_processor, "extract_text_from_file", unreadable)
            await library.add()

            document = await get("doc", owner_id="owner")
            assert document.status.value == "failed"
            assert failures == {"get": 0, "mark_failed": 0}
            assert not library.processor._in_flight

    @pytest.mark.parametrize("keep_the_file", [True, False])
    async def test_a_finished_document_stays_finished_when_the_database_fails(
        self, open_library, monkeypatch, keep_the_file
    ):
        monkeypatch.setattr(document_processor, "RETRY_DELAYS", (0,))
        async with open_library() as library:
            monkeypatch.setattr(
                library.processor.settings, "retain_source_files", keep_the_file
            )
            get, save_index = library.repository.get, library.repository.save_index
            step = "get" if keep_the_file else "clear_storage_path"
            works = getattr(library.repository, step)

            async def fail_once(*_args, **_kwargs):
                monkeypatch.setattr(library.repository, step, works)
                raise RuntimeError("database is locked")

            async def save_then_lose(*args, **kwargs):
                saved = await save_index(*args, **kwargs)
                monkeypatch.setattr(library.repository, step, fail_once)
                return saved

            monkeypatch.setattr(library.repository, "save_index", save_then_lose)
            updates = []
            await library.add(progress_callback=updates.append)

            document = await get("doc", owner_id="owner")
            assert document.status.value == "completed"
            assert bool(document.storage_path) == keep_the_file
            assert updates[-1]["status"] == "completed"

    async def test_a_database_that_stays_away_does_not_break_the_caller(
        self, open_library, monkeypatch
    ):
        monkeypatch.setattr(document_processor, "RETRY_DELAYS", (0,))
        monkeypatch.setattr(
            document_processor,
            "extract_text_from_file",
            AsyncMock(side_effect=RuntimeError("database is locked")),
        )
        async with open_library() as library:
            monkeypatch.setattr(
                library.repository,
                "mark_failed",
                AsyncMock(side_effect=RuntimeError("database is locked")),
            )
            await library.add()
            assert not library.processor._in_flight
            monkeypatch.undo()
            # The next start of the service finishes it.
            assert await library.processor.fail_interrupted() == 1

    async def test_deleting_says_when_the_original_was_not_found(
        self, open_library, caplog
    ):
        async with open_library() as library:
            source = await library.add()
            source.rename(source.with_name("moved.txt"))

            assert await library.processor.delete_document("doc", "owner") is True

        assert "original file of a deleted document was not found" in caplog.text

    async def test_nothing_is_saved_for_a_document_that_is_gone(self, open_library):
        async with open_library() as library:
            saved = await library.repository.save_index(
                "gone", "owner", [{"id": "gone_0", "chunk_index": 0, "content": "x"}]
            )
            assert saved is None
            chunks = await library.repository.get_chunks("gone", owner_id=ANY_OWNER)
            assert chunks == []


class TestReindexing:
    """#78: POST /api/documents/{id}/index honors options and falls back."""

    def test_rejects_overlap_greater_or_equal_chunk_size(self, client, app):
        headers = _mint_headers(app, "reindex_val_user")
        response = client.post(
            "/api/documents/any-id/index",
            headers=headers,
            json={"content": "hello", "chunk_size": 200, "chunk_overlap": 200},
        )
        assert response.status_code == 422

    def test_reindex_omitted_content_uses_extracted_text_and_syncs_chunks(
        self, client, app
    ):
        headers = _mint_headers(app, "reindex_sync_user")
        body = (
            b"Alpha sentence one about quantum indexing. " * 8
            + b"Beta sentence two about synchronization."
        )
        upload = _upload(client, headers, "reindex.txt", body)
        assert upload.status_code == 202
        doc_id = upload.json()["document_id"]
        initial = _wait_for_terminal(client, headers, doc_id)
        assert initial["status"] == "completed"

        response = client.post(
            f"/api/documents/{doc_id}/index",
            headers=headers,
            json={
                "chunk_size": 120,
                "chunk_overlap": 10,
                "metadata": {"tags": ["alpha", "beta"], "nested": {"tier": 1}},
            },
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["success"] is True
        assert data["chunks_indexed"] > initial["chunk_count"]

        status_after = client.get(
            f"/api/documents/{doc_id}/status", headers=headers
        ).json()
        assert status_after["chunk_count"] == data["chunks_indexed"]

        client.delete(f"/api/documents/{doc_id}", headers=headers)

    def test_indexing_a_failed_document_makes_it_searchable(self, client, app):
        """Search skips failed documents, so success has to mean it is found."""
        headers = _mint_headers(app, "reindex_failed_user")
        upload = _upload(client, headers, "failed.txt", b"Placeholder text.")
        doc_id = upload.json()["document_id"]
        _wait_for_terminal(client, headers, doc_id)
        repository = app.state.container.document_repository
        client.portal.call(repository.mark_failed, doc_id, "Interrupted.")

        response = client.post(
            f"/api/documents/{doc_id}/index",
            headers=headers,
            json={"content": "Recovered Zephyr clause."},
        )
        assert response.status_code == 200, response.text
        document = client.get(f"/api/documents/{doc_id}", headers=headers).json()
        assert document["status"] == "completed"
        assert not document.get("error")
        assert document["result"]["original_text"] == "Recovered Zephyr clause."
        found = client.post(
            "/api/search", headers=headers, json={"query": "Recovered Zephyr clause"}
        ).json()["results"]
        assert [hit["document_id"] for hit in found] == [doc_id]

    def test_caller_metadata_cannot_replace_system_fields(self, client, app):
        """A forged page_number would be cited as the page the text came from."""
        headers = _mint_headers(app, "reindex_meta_user")
        upload = _upload(client, headers, "meta.txt", b"Unpaginated Zephyr clause.")
        doc_id = upload.json()["document_id"]
        _wait_for_terminal(client, headers, doc_id)

        forged = {
            "page_number": 99,
            "owner_id": "someone_else",
            "document_id": "another-doc",
            "chunk_index": 7,
        }
        response = client.post(
            f"/api/documents/{doc_id}/index",
            headers=headers,
            json={"metadata": {**forged, "": forged, "tag": "kept", "list": [1, "b"]}},
        )
        assert response.status_code == 200, response.text

        results = client.post(
            "/api/search",
            headers=headers,
            json={"query": "Zephyr clause", "document_id": doc_id},
        ).json()["results"]
        assert [r["document_id"] for r in results] == [doc_id]
        metadata = results[0]["metadata"]
        assert "page_number" not in metadata
        assert metadata["owner_id"] == "reindex_meta_user"
        assert metadata["chunk_index"] == 0
        assert metadata["tag"] == "kept"
        assert metadata["list"] == [1, "b"]
        client.delete(f"/api/documents/{doc_id}", headers=headers)

    def test_index_failure_does_not_expose_the_exception(self, client, app, monkeypatch):
        headers = _mint_headers(app, "reindex_fail_user")
        upload = _upload(client, headers, "fail.txt", b"Zephyr clause to re-index.")
        doc_id = upload.json()["document_id"]
        _wait_for_terminal(client, headers, doc_id)

        async def fail(*_args, **_kwargs):
            raise RuntimeError("no such file: /srv/models/internal.bin")

        monkeypatch.setattr(app.state.container.retrieval_service, "prepare_index", fail)
        response = client.post(f"/api/documents/{doc_id}/index", headers=headers, json={})

        assert response.status_code == 500
        assert response.json()["detail"] == "The document could not be indexed."
