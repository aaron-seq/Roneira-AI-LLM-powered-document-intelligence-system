"""What a user can rely on for their documents, checked through the API.

Nothing here depends on where the search vectors are stored.
"""

from __future__ import annotations

import os
import time
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from backend.core.config import get_settings
from backend.services.document_comparison import MAX_CHANGES


class Person:
    """Someone signed in, with an account of their own."""

    def __init__(self, client, app, name: str):
        self.client = client
        self.repository = app.state.container.document_repository
        self.database = app.state.container.db_manager
        self.user_id = f"{name}-{uuid.uuid4().hex[:8]}"
        token = app.state.container.auth_service.create_access_token(
            {"sub": self.user_id, "username": self.user_id, "roles": ["user"]}
        )
        self.headers = {"Authorization": f"Bearer {token}"}

    def upload(self, text: str) -> str:
        response = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            files={"file": ("document.txt", text.encode())},
        )
        assert response.status_code == 202, response.text
        document_id = response.json()["document_id"]
        deadline = time.monotonic() + 30
        while (status := self.status(document_id))["status"] != "completed":
            assert status["status"] != "failed", status
            assert time.monotonic() < deadline, status
            time.sleep(0.02)
        return document_id

    def status(self, document_id: str) -> dict:
        return self.client.get(
            f"/api/documents/{document_id}/status", headers=self.headers
        ).json()

    def index(self, document_id: str, **body):
        return self.client.post(
            f"/api/documents/{document_id}/index", headers=self.headers, json=body
        )

    def search(self, query: str, **options) -> list[dict]:
        response = self.client.post(
            "/api/search", headers=self.headers, json={"query": query, **options}
        )
        assert response.status_code == 200, response.text
        return response.json()["results"]

    def sources(self, question: str, **options) -> list[dict]:
        """What an answer to this question would cite."""
        response = self.client.post(
            "/api/chat", headers=self.headers, json={"message": question, **options}
        )
        assert response.status_code == 200, response.text
        return response.json()["sources"]

    def stored(self, document_id: str):
        """The database row, or its passages, as the server keeps them."""

        async def read():
            return (
                await self.repository.get(document_id, owner_id=self.user_id),
                await self.repository.get_chunks(document_id, owner_id=self.user_id),
            )

        return self.client.portal.call(read)

    def sql(self, statement: str, **values) -> None:
        async def run():
            async with self.database.get_session() as session:
                await session.execute(text(statement), values)

        self.client.portal.call(run)


@pytest.fixture
def person(client, app):
    return lambda name="ann": Person(client, app, name)


class TestOnlyYourOwnDocuments:
    def test_nobody_else_can_replace_the_text(self, person):
        ann, ben = person("ann"), person("ben")
        document_id = ann.upload("Kestrel escrow clause.")

        response = ben.index(document_id, content="Forged clause.")

        assert response.status_code == 404
        assert [hit["content"] for hit in ann.search("Kestrel escrow clause")] == [
            "Kestrel escrow clause."
        ]

    def test_search_and_answers_use_only_your_own(self, person):
        ann, ben = person("ann"), person("ben")
        hers = ann.upload("The Osprey indemnity cap is nine million.")
        his = ben.upload("The Osprey indemnity cap is two hundred.")

        question = "What is the Osprey indemnity cap?"
        assert {hit["document_id"] for hit in ben.search(question)} == {his}
        assert {source["document_id"] for source in ben.sources(question)} == {his}
        # Naming someone else's document does not open it.
        assert ben.sources(question, document_id=hers) == []
        assert ben.search(question, document_id=hers) == []

    def test_a_failed_document_is_not_used(self, client, person):
        """It may hold half a text, or what is left of a delete that went wrong."""
        ann = person()
        document_id = ann.upload("Siskin royalty clause.")
        assert ann.sources("Siskin royalty clause")

        client.portal.call(ann.repository.mark_failed, document_id, "It broke.")

        assert ann.search("Siskin royalty clause") == []
        assert ann.sources("Siskin royalty clause") == []


class TestCitations:
    TEXT = "--- Page 3 ---\nAlpha preamble.\n\n--- Page 4 ---\n" + (
        "The Dunlin tariff schedule applies. " * 12
    )

    def test_a_passage_names_its_page_and_position(self, person):
        ann = person()
        document_id = ann.upload("Draft.")
        assert (
            ann.index(
                document_id, content=self.TEXT, chunk_size=100, chunk_overlap=20
            ).status_code
            == 200
        )

        _, passages = ann.stored(document_id)
        assert [p.page_number for p in passages] == [3] + [4] * (len(passages) - 1)
        assert len(passages) > 3
        for passage in passages:
            quoted = self.TEXT[passage.start_char : passage.end_char]
            assert quoted.strip() == passage.content

        hit = ann.search("Dunlin tariff schedule", top_k=1)[0]
        assert hit["metadata"]["page_number"] == 4
        source = ann.sources("Which Dunlin tariff schedule applies?", rag_top_k=1)[0]
        assert source["page_number"] == 4

    def test_the_search_runs_on_the_question_as_typed(self, person):
        """An address in the question is often the very thing to look for."""
        ann = person()
        ann.upload("bruno.keller@example.org keeps the archive.")
        wanted = ann.upload("alice.engineer@example.org keeps the vault.")

        sources = ann.sources("alice.engineer@example.org", rag_top_k=1)

        assert [source["document_id"] for source in sources] == [wanted]

    def test_filler_words_alone_are_not_a_match(self, person):
        ann = person()
        ann.upload("The invoice is due and it is payable to the supplier.")

        assert ann.sources("What is the capital of France?") == []


class TestIndexingAgain:
    def test_the_new_text_replaces_the_old_passages(self, person):
        ann = person()
        document_id = ann.upload("Old Bittern text.")

        assert ann.index(document_id, content="New Plover text.").status_code == 200

        _, passages = ann.stored(document_id)
        assert [passage.content for passage in passages] == ["New Plover text."]
        assert [hit["content"] for hit in ann.search("Bittern Plover")] == [
            "New Plover text."
        ]

    def test_after_a_failure_the_old_text_is_found_with_its_page(self, person):
        ann = person()
        document_id = ann.upload("Draft.")
        ann.index(document_id, content="--- Page 5 ---\nHeron warranty clause.")

        # The database refuses the new passages when the old ones are gone.
        ann.sql(
            "CREATE TRIGGER disk_full BEFORE INSERT ON document_chunks "
            "WHEN NEW.content LIKE 'Omega%' "
            "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        )
        try:
            assert ann.index(document_id, content="Omega.").status_code == 500
        finally:
            ann.sql("DROP TRIGGER disk_full")

        hits = ann.search("Heron warranty clause")
        assert [(h["content"], h["metadata"]["page_number"]) for h in hits] == [
            ("Heron warranty clause.", 5)
        ]


class TestComparing:
    @pytest.mark.parametrize("kind", ["added", "removed", "changed"])
    def test_the_counts_include_changes_too_many_to_list(self, client, person, kind):
        ann, n = person(), MAX_CHANGES + 5
        fee = "The fee for item {} is ten dollars a month."
        with_fees = "\n\n".join(
            f"Shared clause {i}.\n\n{fee.format(i)}" for i in range(n)
        )
        left, right = {
            "added": ("\n\n".join(f"Shared clause {i}." for i in range(n)), with_fees),
            "removed": (with_fees, "\n\n".join(f"Shared clause {i}." for i in range(n))),
            "changed": (with_fees, with_fees.replace("ten dollars", "six dollars")),
        }[kind]

        result = client.get(
            "/api/documents/compare",
            headers=ann.headers,
            params={"left": ann.upload(left), "right": ann.upload(right)},
        ).json()

        assert result[kind] == n
        assert len(result["changes"]) == MAX_CHANGES
        assert result["truncated"] is True

    def test_a_refusal_names_the_file_and_not_its_id(self, client, person):
        ann = person()
        left, right = ann.upload("One clause."), ann.upload("Another clause.")
        ann.sql("UPDATE documents SET extracted_text = '' WHERE id = :id", id=right)

        def detail(other):
            return client.get(
                "/api/documents/compare",
                headers=ann.headers,
                params={"left": left, "right": other},
            ).json()["detail"]

        assert detail(right).startswith("document.txt has no extracted text")
        assert "missing-id" not in detail("missing-id")


class TestPersonalData:
    def test_a_guess_is_not_counted_as_certain(self, person):
        """Any nine digits may be a US social security number."""
        ann = person()
        document_id = ann.upload("Order 123456789, sent to ann@example.org.")
        found = ann.status(document_id)["ai_insights"]["pii"]

        assert found["by_type"] == {"SSN": 1, "EMAIL": 1}
        assert (found["found"], found["confident"]) == (2, 1)
        assert [position["type"] for position in found["positions"]] == ["EMAIL"]


class TestDeleting:
    def test_the_uploaded_file_goes_too(self, client, person):
        ann = person()
        document_id = ann.upload("Merlin secret clause.")
        document, _ = ann.stored(document_id)
        assert os.path.exists(document.storage_path)

        response = client.delete(f"/api/documents/{document_id}", headers=ann.headers)

        assert response.status_code == 200
        assert not os.path.exists(document.storage_path)

    def test_nobody_else_can_delete_the_text_or_the_file(self, client, person):
        ann, ben = person("ann"), person("ben")
        document_id = ann.upload("Merlin secret clause.")
        address = f"/api/documents/{document_id}"

        assert client.delete(address, headers=ben.headers).status_code == 404

        original = client.get(f"{address}/source", headers=ann.headers)
        assert original.content == b"Merlin secret clause."
        assert len(ann.search("Merlin secret clause")) == 1


class TestWhoWroteTheSummary:
    @pytest.mark.parametrize("enrichment", ["completed", "partial"])
    def test_only_a_finished_analysis_counts_as_the_model(
        self, app, person, monkeypatch, enrichment
    ):
        async def analyse(text, metadata):
            return {"summary": "Written by the model.", "enrichment": enrichment}

        monkeypatch.setattr(
            app.state.container.document_processor,
            "llm_service",
            SimpleNamespace(
                is_initialized=True, is_available=True, enhance_document_data=analyse
            ),
        )
        ann = person()
        insights = ann.status(ann.upload("The Curlew lease ends in May."))["ai_insights"]

        if enrichment == "completed":
            assert insights["summary_source"] == "llm"
            assert insights["summary"] == "Written by the model."
        else:
            assert insights["summary_source"] != "llm"
            assert insights["summary"] == "The Curlew lease ends in May."


class TestSupportedFormats:
    """The upload page shows these texts to everyone, signed in or not."""

    @pytest.mark.parametrize(
        ("setting", "value", "reason"),
        [
            ("enable_ocr", False, "OCR is disabled (ENABLE_OCR=false)."),
            (
                "tesseract_path",
                "/srv/private/tesseract",
                "OCR is unavailable on the server.",
            ),
        ],
    )
    def test_missing_ocr_is_reported_without_server_details(
        self, client, monkeypatch, setting, value, reason
    ):
        monkeypatch.setattr(get_settings(), setting, value)

        body = client.get("/api/documents/formats/supported").json()

        assert body["ocr_available"] is False
        assert body["ocr_reason"] == reason
