"""What a request to index a document again accepts."""

import time

import pytest
from pydantic import ValidationError

from backend.common.helpers import MAX_TEXT_CHARS
from backend.core.config import get_settings
from backend.models.chat_models import IndexDocumentRequest
from backend.models.responses import (
    DocumentChange,
    DocumentStatusResponse,
    DocumentUploadResponse,
)


def _upload(client, headers, name="lease.txt", body=b"The zebra lease. " * 200):
    response = client.post(
        "/api/documents/upload", headers=headers, files={"file": (name, body)}
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = client.get(f"/api/documents/{document_id}/status", headers=headers)
        if status.json()["status"] == "completed":
            return document_id
        time.sleep(0.05)
    pytest.fail(f"document did not finish processing: {status.text}")


class TestChunkSettings:
    @pytest.fixture
    def server_settings(self, monkeypatch):
        monkeypatch.setattr(get_settings(), "chunk_size", 600)
        monkeypatch.setattr(get_settings(), "chunk_overlap", 60)

    @pytest.mark.parametrize(
        ("body", "size", "overlap"),
        [
            ({}, 600, 60),
            ({"chunk_overlap": 0}, 600, 0),
            # The overlap keeps the server's share of the chunk, or less.
            ({"chunk_size": 150}, 150, 15),
            ({"chunk_size": 5000}, 5000, 60),
            ({"chunk_size": 200, "chunk_overlap": 100}, 200, 100),
        ],
    )
    def test_what_is_left_out_comes_from_the_server(
        self, server_settings, body, size, overlap
    ):
        request = IndexDocumentRequest(**body)
        assert (request.chunk_size, request.chunk_overlap) == (size, overlap)

    @pytest.mark.parametrize(
        "body",
        [
            {"chunk_overlap": 600},
            {"chunk_overlap": 301},
            {"chunk_size": 200, "chunk_overlap": 200},
            {"chunk_size": 1001, "chunk_overlap": 1000},
        ],
    )
    def test_an_overlap_above_half_of_the_chunk_is_refused(self, server_settings, body):
        with pytest.raises(ValidationError, match="at most half of chunk_size"):
            IndexDocumentRequest(**body)

    def test_a_small_chunk_size_alone_is_accepted(self, client, auth_headers):
        document_id = _upload(client, auth_headers)
        url = f"/api/documents/{document_id}/index"

        by_default = client.post(url, headers=auth_headers, json={})
        smaller = client.post(url, headers=auth_headers, json={"chunk_size": 150})
        assert by_default.status_code == smaller.status_code == 200, smaller.text
        assert smaller.json()["chunks_indexed"] > by_default.json()["chunks_indexed"]

        refused = client.post(
            url, headers=auth_headers, json={"chunk_size": 100, "chunk_overlap": 100}
        )
        assert refused.status_code == 422


class TestUnfinishedDocuments:
    @pytest.mark.parametrize("status", ["queued", "processing"])
    def test_indexing_waits_until_processing_is_done(
        self, client, app, auth_headers, status
    ):
        """Both would write the text and the index, in either order."""
        from backend.core.models import DocumentStatus

        document_id = _upload(client, auth_headers)
        repository = app.state.container.document_repository

        def set_status(value):
            client.portal.call(
                lambda: repository.update_progress(
                    document_id, status=DocumentStatus(value)
                )
            )

        set_status(status)
        response = client.post(
            f"/api/documents/{document_id}/index",
            headers=auth_headers,
            json={"content": "Replacement text."},
        )
        assert response.status_code == 409
        assert "still being processed" in response.json()["detail"]

        detail = client.get(f"/api/documents/{document_id}", headers=auth_headers).json()
        assert "zebra" in detail["result"]["original_text"]
        set_status("completed")


class TestReplacementText:
    def test_a_page_number_can_be_any_length(self, client, auth_headers):
        """Python refuses to convert a number with thousands of digits."""
        document_id = _upload(client, auth_headers)
        text = f"--- Page {'7' * 5000} ---\nThe zebra lease."
        response = client.post(
            f"/api/documents/{document_id}/index",
            headers=auth_headers,
            json={"content": text},
        )
        assert response.status_code == 200, response.text

    def test_the_metadata_has_a_limit(self, client, auth_headers):
        """Every search result repeats it."""
        answers = [
            client.post(
                "/api/documents/some-id/index",
                headers=auth_headers,
                json={"metadata": {"note": "é" * length}},
            ).status_code
            for length in (9_000, 11_000)
        ]
        assert answers == [404, 422]

    def test_it_has_the_limit_of_an_uploaded_text(self, client, auth_headers):
        response = client.post(
            "/api/documents/some-id/index",
            headers=auth_headers,
            json={"content": "a" * (MAX_TEXT_CHARS + 1)},
        )
        assert response.status_code == 422

    def test_the_document_shows_the_text_that_search_finds(self, client, auth_headers):
        document_id = _upload(client, auth_headers)
        before = client.get(f"/api/documents/{document_id}", headers=auth_headers).json()

        text = "The walrus lease. Write to walrus@example.com about the walrus."
        response = client.post(
            f"/api/documents/{document_id}/index",
            headers=auth_headers,
            json={"content": text},
        )
        assert response.status_code == 200, response.text

        after = client.get(f"/api/documents/{document_id}", headers=auth_headers).json()
        assert after["result"]["original_text"] == text
        # What is said about the text has to be about this text.
        assert after["word_count"] == len(text.split())
        assert "walrus" in after["ai_insights"]["summary"]
        assert after["ai_insights"]["pii"] != before["ai_insights"]["pii"]
        assert after["completed_at"] == before["completed_at"]

    @pytest.mark.asyncio
    async def test_text_that_was_supplied_has_no_unread_pages(self, client, app):
        from backend.core.models import DocumentStatus

        repository = app.state.container.document_repository
        processor = app.state.container.document_processor
        document_id = "scan-with-supplied-text"
        await repository.create(
            document_id=document_id,
            owner_id="scan_owner",
            filename="scan.pdf",
            size_bytes=1,
            checksum="0",
        )
        await repository.mark_failed(
            document_id,
            "No text",
            doc_metadata={"pages": 3, "ocr_skipped_pages": [1, 2, 3]},
        )
        await processor.reindex_document(
            document_id, "scan_owner", content="Typed by hand."
        )
        document = await repository.get(document_id, owner_id="scan_owner")
        assert document.status is DocumentStatus.COMPLETED
        assert document.to_status_dict()["ocr_skipped_pages"] == []
        assert document.page_count == 3

    def test_indexing_the_stored_text_keeps_the_analysis(
        self, client, app, auth_headers, monkeypatch
    ):
        document_id = _upload(client, auth_headers)
        url = f"/api/documents/{document_id}"
        before = client.get(url, headers=auth_headers).json()

        async def not_needed(*_args):
            raise AssertionError("the text did not change")

        processor = app.state.container.document_processor
        monkeypatch.setattr(processor, "_enrich", not_needed)
        assert client.post(f"{url}/index", headers=auth_headers, json={}).is_success
        after = client.get(url, headers=auth_headers).json()
        assert after["ai_insights"] == before["ai_insights"]
        assert after["word_count"] == before["word_count"]


class TestFixedValues:
    """The web app decides what to show by these, so none may be unexpected."""

    def test_an_unknown_value_cannot_be_sent(self):
        for model, values in (
            (DocumentStatusResponse, {"document_id": "a", "status": "done"}),
            (
                DocumentUploadResponse,
                {"document_id": "a", "filename": "a.txt", "status": "done"},
            ),
            (DocumentChange, {"kind": "moved"}),
        ):
            with pytest.raises(ValidationError):
                model(**values)

    def test_the_api_description_lists_them(self, client):
        schemas = client.get("/api/openapi.json").json()["components"]["schemas"]
        assert schemas["DocumentStatus"]["enum"] == [
            "queued",
            "processing",
            "completed",
            "failed",
        ]
        kinds = schemas["DocumentChange"]["properties"]["kind"]["enum"]
        assert kinds == ["added", "removed", "changed"]


class TestLateLanguageModel:
    @pytest.mark.asyncio
    async def test_an_upload_notices_a_model_that_started_late(self):
        from types import SimpleNamespace

        from backend.services.document_processor import DocumentProcessorService

        class Late:
            is_initialized = is_available = False

            async def check_recovery(self):
                self.is_initialized = self.is_available = True

            async def enhance_document_data(self, _text, _metadata):
                return {"enrichment": "completed", "summary": "Written by the model."}

        processor = DocumentProcessorService(SimpleNamespace(), SimpleNamespace(), Late())
        analysis = await processor._enrich("The zebra lease.", {}, {})
        assert analysis["summary"] == "Written by the model."
