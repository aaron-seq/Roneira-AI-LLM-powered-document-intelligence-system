"""Exporting a document's analysis.

An export is the most likely thing to be pasted into a ticket or attached to
an email, so it has to say plainly that it is not redacted.
"""

from __future__ import annotations

import re
import time

import pytest

from backend.services.document_export import (
    render_comparison_markdown,
    render_markdown,
)

DOCUMENT = {
    "document_id": "abc123",
    "filename": "invoice.pdf",
    "page_count": 2,
    "word_count": 180,
    "checksum": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "embeddings_are_real": True,
    "ai_insights": {
        "summary": "ACME billed Contoso 12,480.00 for the migration.",
        "summary_source": "extractive",
        "entities": {"EMAIL": ["accounts@contoso.example"], "MONEY": ["$12,480.00"]},
        "pii": {"found": 2, "confident": 2, "by_type": {"SSN": 1, "EMAIL": 1}},
    },
    "result": {
        "original_text": "ACME Corporation Invoice INV-2025-1001.",
        "metadata": {"ocr_pages": [2]},
    },
}


class TestMarkdownExport:
    def test_includes_the_headline_facts(self):
        markdown = render_markdown(DOCUMENT)

        assert markdown.startswith("# invoice.pdf")
        assert "2 pages" in markdown
        assert "180 words" in markdown

    def test_labels_an_extractive_summary_as_the_documents_own_words(self):
        markdown = render_markdown(DOCUMENT)

        assert "no model was involved" in markdown
        assert "ACME billed Contoso" in markdown

    def test_flags_ocr_pages_so_the_reader_can_weigh_them(self):
        markdown = render_markdown(DOCUMENT)

        assert "Page(s) 2" in markdown
        assert "OCR" in markdown

    def test_flags_personal_data_and_says_the_text_is_not_redacted(self):
        """The text is exported whole, so the values it warns about are in it."""
        document = {
            **DOCUMENT,
            "ai_insights": {
                **DOCUMENT["ai_insights"],
                "pii": {"found": 1, "confident": 1, "by_type": {"SSN": 1}},
            },
            "result": {
                "original_text": "SSN 123-45-6789",
                "metadata": {},
            },
        }

        markdown = render_markdown(document)

        assert "1 x ssn" in markdown
        assert "Nothing is redacted" in markdown
        assert "123-45-6789" in markdown

    @pytest.mark.parametrize("found", [0, 2])
    def test_a_partial_check_for_personal_data_is_disclosed(self, found):
        pii = {"found": found, "by_type": {"SSN": found}, "truncated": True}
        document = {**DOCUMENT, "ai_insights": {"pii": pii}}
        assert "Only the first part" in render_markdown(document)

        pii["truncated"] = False
        assert "Only the first part" not in render_markdown(document)

    def test_pages_that_were_not_read_are_named(self):
        document = {**DOCUMENT, "ocr_skipped_pages": [3, 7]}
        assert "Page(s) 3, 7 could not be read" in render_markdown(document)
        assert "could not be read" not in render_markdown(DOCUMENT)

    def test_a_keyword_only_index_is_disclosed(self):
        markdown = render_markdown({**DOCUMENT, "embeddings_are_real": False})

        assert "keywords" in markdown

    def test_a_bare_document_still_renders(self):
        assert render_markdown({"document_id": "x"}).startswith("# x")


#: Loads an address, or runs, wherever a Markdown viewer renders it.
ACTIVE = "![x](https://a.example/p.png) <img src=x onerror=run()> [a](javascript:run())"


class TestTextStaysText:
    """Text from a document must not become an active part of the export."""

    def _active_parts(self, exported):
        outside = re.sub(r"(?ms)^(`{3,})$.*?^\1$", "", exported)
        return re.findall(r"(?<!\\)(?:\[|<)(?!/?sub)", outside)

    def test_nothing_in_a_document_is_active_in_its_export(self):
        exported = render_markdown(
            {
                **DOCUMENT,
                "filename": f"{ACTIVE}.pdf",
                "ai_insights": {
                    "summary": f"{ACTIVE}\n# Not a heading",
                    "entities": {"URL": [ACTIVE]},
                },
                "result": {"original_text": f"Before\n```\n{ACTIVE}\n````\n{ACTIVE}"},
            }
        )

        assert self._active_parts(exported) == []
        assert "\n# Not a heading" not in exported
        assert "a.example/p.png" in exported

    def test_nothing_in_a_comparison_is_active_in_its_export(self):
        exported = render_comparison_markdown(
            {
                **TestComparisonExport.COMPARISON,
                "left_filename": ACTIVE,
                "changes": [{"kind": "changed", "left": [ACTIVE], "right": [ACTIVE]}],
            }
        )

        assert self._active_parts(exported) == []


class TestComparisonExport:
    COMPARISON = {
        "left_filename": "v1.txt",
        "right_filename": "v2.txt",
        "similarity": 0.75,
        "changed": 1,
        "added": 1,
        "removed": 0,
        "changes": [
            {
                "kind": "changed",
                "left": ["Payment terms are net 30 days."],
                "right": ["Payment terms are net 45 days."],
                "left_page": 1,
                "right_page": 1,
            }
        ],
        "truncated": False,
    }

    def test_renders_both_sides_of_a_change(self):
        markdown = render_comparison_markdown(self.COMPARISON)

        assert "v1.txt → v2.txt" in markdown
        assert "75% unchanged" in markdown
        assert "~~Payment terms are net 30 days.~~" in markdown
        assert "- Payment terms are net 45 days." in markdown

    @pytest.mark.parametrize(
        ("left", "right", "label"),
        [
            (1, 1, " \u2014 page 1"),
            (1, 3, " \u2014 left p. 1, right p. 3"),
            (2, None, " \u2014 left p. 2"),
            (None, 4, " \u2014 right p. 4"),
            (None, None, ""),
        ],
    )
    def test_the_heading_names_the_page_on_each_side(self, left, right, label):
        """Same wording as formatComparisonPageLabel in the UI."""
        change = {
            **self.COMPARISON["changes"][0],
            "left_page": left,
            "right_page": right,
        }
        markdown = render_comparison_markdown({**self.COMPARISON, "changes": [change]})

        assert f"## Changed{label}\n" in markdown

    def test_names_the_pages_that_were_not_compared(self):
        markdown = render_comparison_markdown(
            {
                **self.COMPARISON,
                "left_unread_pages": [2, 3],
                "right_unread_pages": [],
            }
        )
        assert "not compared: page(s) 2, 3 of v1.txt." in markdown
        assert "of v2.txt" not in markdown
        assert "not compared" not in render_comparison_markdown(self.COMPARISON)

    def test_says_the_result_is_not_generated(self):
        assert "nothing here is generated" in render_comparison_markdown(self.COMPARISON)


def _upload(client, headers, name, body):
    response = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": (name, body.encode(), "text/plain")},
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        status = client.get(
            f"/api/documents/{document_id}/status", headers=headers
        ).json()
        if status["status"] in ("completed", "failed"):
            assert status["status"] == "completed", status
            return document_id
        time.sleep(0.05)
    pytest.fail("document did not finish processing")


class TestExportEndpoint:
    BODY = (
        "ACME Corporation Invoice INV-2025-1001.\n\n"
        "Contact accounts@contoso.example about the $12,480.00 balance.\n"
    )

    def test_exports_markdown_as_a_download(self, client, auth_headers):
        document_id = _upload(client, auth_headers, "export_me.txt", self.BODY)

        response = client.get(
            f"/api/documents/{document_id}/export", headers=auth_headers
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/markdown")
        assert "attachment" in response.headers["content-disposition"]
        assert response.text.startswith("# export_me.txt")

    @pytest.mark.parametrize(
        "name",
        [
            "契約書.txt",
            "Q3 \u2013 report.txt",
            'a "quoted" name.txt',
            "two\r\nX-Injected: 1.txt",
        ],
    )
    def test_any_filename_can_be_exported(self, client, app, auth_headers, name):
        from urllib.parse import unquote

        document_id = _upload(client, auth_headers, "plain.txt", self.BODY)

        async def rename():
            from sqlalchemy import update

            from backend.core.models import Document

            async with app.state.container.db_manager.get_session() as session:
                await session.execute(
                    update(Document)
                    .where(Document.id == document_id)
                    .values(filename=name)
                )

        client.portal.call(rename)
        response = client.get(
            f"/api/documents/{document_id}/export", headers=auth_headers
        )

        assert response.status_code == 200
        assert "x-injected" not in response.headers
        plain, encoded = (
            response.headers["content-disposition"]
            .removeprefix("attachment; filename=")
            .split("; filename*=utf-8''")
        )
        assert unquote(encoded) == f"{name}.md"
        assert plain.startswith('"') and plain.endswith('.md"')
        assert plain.count('"') == 2 and plain.isascii()

    def test_another_users_document_cannot_be_exported(
        self, client, admin_headers, auth_headers
    ):
        document_id = _upload(client, auth_headers, "private.txt", self.BODY)

        response = client.get(
            f"/api/documents/{document_id}/export", headers=admin_headers
        )

        assert response.status_code == 404

    def test_export_requires_authentication(self, client):
        assert client.get("/api/documents/anything/export").status_code == 401

    def test_comparison_exports_markdown(self, client, auth_headers):
        left = _upload(client, auth_headers, "cmp_a.txt", self.BODY)
        right = _upload(client, auth_headers, "cmp_b.txt", self.BODY + "\nExtra.\n")

        response = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={"left": left, "right": right, "fmt": "markdown"},
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/markdown")
        assert "cmp_a.txt" in response.text

    def test_an_unknown_format_is_rejected(self, client, auth_headers):
        response = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={"left": "a", "right": "b", "fmt": "pdf"},
        )

        assert response.status_code == 422
