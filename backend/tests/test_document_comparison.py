"""Comparing two documents.

The result is derived from the stored text of both documents, so unlike chat
it does not depend on the LLM and cannot report a change that is not there.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from docx import Document as DocxDocument

from backend.common.helpers import extract_text_from_file
from backend.services import document_comparison
from backend.services.document_comparison import (
    ComparisonRunning,
    ComparisonTooLong,
    compare_documents,
    compare_for,
    split_paragraphs,
)
from backend.tests.conftest import pdf_with_lines

CONTRACT_V1 = (
    "--- Page 1 ---\n"
    "Master Services Agreement between ACME Corporation and Contoso Ltd.\n\n"
    "Payment terms are net 30 days from invoice date.\n\n"
    "Either party may terminate with 90 days written notice.\n"
)

CONTRACT_V2 = (
    "--- Page 1 ---\n"
    "Master Services Agreement between ACME Corporation and Contoso Ltd.\n\n"
    "Payment terms are net 45 days from invoice date.\n\n"
    "Either party may terminate with 90 days written notice.\n\n"
    "Late payments accrue interest at 1.5 percent per month.\n"
)


class TestParagraphSplitting:
    def test_page_markers_become_page_numbers_not_content(self):
        paragraphs = split_paragraphs(CONTRACT_V1)

        assert all("--- Page" not in p.text for p in paragraphs)
        assert all(p.page == 1 for p in paragraphs)

    def test_reflowed_whitespace_is_not_a_difference(self):
        """A paragraph rewrapped at a different width has not changed."""
        wrapped = "Payment terms are\nnet 30 days\nfrom invoice date."
        flat = "Payment terms are net 30 days from invoice date."

        assert split_paragraphs(wrapped)[0].text == split_paragraphs(flat)[0].text

    def test_pages_are_tracked_across_a_multi_page_document(self):
        content = (
            "--- Page 1 ---\nFirst page body text here.\n\n"
            "--- Page 2 ---\nSecond page body text here.\n"
        )
        pages = [p.page for p in split_paragraphs(content)]
        assert pages == [1, 2]


class TestParagraphsInFiles:
    """One edit must not mark a whole page or file as changed."""

    TERMS = [
        "The tenant pays the rent on the",
        "first day of every month.",
        "The deposit is 900 euros.",
        "Pets need written permission.",
    ]

    @staticmethod
    def _pdf(terms):
        # The first two lines are one paragraph, set closer than the others.
        return pdf_with_lines(list(zip((700, 686, 660, 634), terms, strict=True)))

    @pytest.mark.asyncio
    async def test_a_pdf_keeps_its_paragraphs(self, tmp_path):
        texts = []
        for name, deposit in (("a.pdf", "900"), ("b.pdf", "950")):
            path = tmp_path / name
            path.write_bytes(
                self._pdf([line.replace("900", deposit) for line in self.TERMS])
            )
            texts.append((await extract_text_from_file(str(path)))[0])

        result = compare_documents(*texts)

        assert [p.text for p in split_paragraphs(texts[0])] == [
            "The tenant pays the rent on the first day of every month.",
            "The deposit is 900 euros.",
            "Pets need written permission.",
        ]
        assert (result["changed"], result["unchanged_paragraphs"]) == (1, 2)

    @pytest.mark.asyncio
    async def test_a_word_file_keeps_its_paragraphs_and_table_rows(self, tmp_path):
        document = DocxDocument()
        document.add_paragraph("The lease starts in March.")
        document.add_paragraph("Pets need written permission.")
        table = document.add_table(rows=2, cols=2)
        for row, cells in zip(
            table.rows, (("Rent", "1450"), ("Deposit", "900")), strict=True
        ):
            for cell, text in zip(row.cells, cells, strict=True):
                cell.text = text
        path = tmp_path / "lease.docx"
        document.save(str(path))

        text, _ = await extract_text_from_file(str(path))

        assert [p.text for p in split_paragraphs(text)] == [
            "The lease starts in March.",
            "Pets need written permission.",
            "Rent | 1450",
            "Deposit | 900",
        ]

    def test_text_without_paragraphs_is_compared_by_line(self):
        """A CSV file, or a PDF read before its paragraphs were kept."""
        rows = [f"item {number},{number * 10}" for number in range(40)]
        edited = [*rows[:20], "item 20,999", *rows[21:]]

        result = compare_documents("\n".join(rows), "\n".join(edited))

        assert (result["changed"], result["unchanged_paragraphs"]) == (1, 39)
        # The other side may well mark its paragraphs.
        mixed = compare_documents("\n".join(rows), "\n\n".join(edited))
        assert (mixed["changed"], mixed["unchanged_paragraphs"]) == (1, 39)


class TestShortParagraphs:
    @pytest.mark.parametrize(
        ("left", "right"),
        [
            ("Rent per month\n\n10", "Rent per month\n\n90"),
            # Nothing before it to join, on this page or at all.
            ("10\n\nRent per month", "90\n\nRent per month"),
            ("10", "90"),
            ("Rent\n--- Page 2 ---\n10", "Rent\n--- Page 2 ---\n90"),
        ],
    )
    def test_a_difference_in_a_short_paragraph_is_reported(self, left, right):
        result = compare_documents(left, right)
        assert result["similarity"] < 1.0
        (change,) = result["changes"]
        assert change["kind"] == "changed"
        assert "10" in change["left"][0] and "90" in change["right"][0]

    def test_a_short_paragraph_is_shown_with_the_one_before_it(self):
        paragraphs = split_paragraphs("Rent per month\n\n10\n--- Page 2 ---\n7\n\nEnd")
        assert [(p.text, p.page) for p in paragraphs] == [
            ("Rent per month 10", None),
            ("7", 2),
            ("End", 2),
        ]


class TestComparison:
    def test_an_identical_document_reports_no_changes(self):
        result = compare_documents(CONTRACT_V1, CONTRACT_V1)

        assert result["changes"] == []
        assert result["similarity"] == 1.0

    def test_a_modified_clause_is_reported_as_changed(self):
        result = compare_documents(CONTRACT_V1, CONTRACT_V2)

        changed = [c for c in result["changes"] if c["kind"] == "changed"]
        assert changed, "the altered payment term should be reported"
        assert "net 30 days" in changed[0]["left"][0]
        assert "net 45 days" in changed[0]["right"][0]

    def test_an_added_clause_is_reported_as_added(self):
        result = compare_documents(CONTRACT_V1, CONTRACT_V2)

        added = [c for c in result["changes"] if c["kind"] == "added"]
        assert added
        assert "interest" in added[0]["right"][0]

    def test_a_removed_clause_is_reported_as_removed(self):
        result = compare_documents(CONTRACT_V2, CONTRACT_V1)

        removed = [c for c in result["changes"] if c["kind"] == "removed"]
        assert removed
        assert "interest" in removed[0]["left"][0]

    def test_changes_carry_the_page_they_are_on(self):
        """A change nobody can locate in the original is not much use."""
        result = compare_documents(CONTRACT_V1, CONTRACT_V2)

        assert all(c["left_page"] == 1 or c["right_page"] == 1 for c in result["changes"])

    def test_unchanged_paragraphs_are_counted(self):
        result = compare_documents(CONTRACT_V1, CONTRACT_V2)

        # The title and the termination clause are untouched.
        assert result["unchanged_paragraphs"] == 2

    def test_similarity_falls_when_documents_diverge(self):
        same = compare_documents(CONTRACT_V1, CONTRACT_V1)["similarity"]
        different = compare_documents(CONTRACT_V1, "Something else entirely here.")[
            "similarity"
        ]

        assert same == 1.0
        assert different < same

    def test_comparing_empty_text_does_not_explode(self):
        result = compare_documents("", "")
        assert result["similarity"] == 1.0
        assert result["changes"] == []


class TestLongComparisons:
    """One comparison may not keep a thread busy without end."""

    def test_many_equal_lines_are_compared_quickly(self):
        left = "\n".join(["Not applicable."] * 2_000)
        right = "\n".join(
            "Not applicable." if n % 2 else f"Clause number {n}." for n in range(2_000)
        )

        started = time.perf_counter()
        result = compare_documents(left, right)

        assert time.perf_counter() - started < 5
        assert result["added"] + result["changed"] > 0

    def test_one_new_row_in_a_long_repetitive_table_is_named(self):
        rows = [f"status {n % 3},ok" for n in range(6_000)]

        result = compare_documents(
            "\n".join(rows), "\n".join([*rows[:3_000], "status 9,failed", *rows[3_000:]])
        )

        assert [change["right"] for change in result["changes"]] == [["status 9,failed"]]
        assert result["unchanged_paragraphs"] == 6_000

    def test_a_long_table_with_few_different_lines_is_compared(self):
        left = [f"line {number * 7919 % 110}" for number in range(30_000)]
        right = [
            "changed" if number % 3_000 == 1 else line for number, line in enumerate(left)
        ]
        result = compare_documents("\n".join(left), "\n".join(right))
        assert (result["changed"], result["added"], result["removed"]) == (10, 0, 0)

    def test_many_short_lines_are_put_together_quickly(self):
        """Adding each to the text so far took minutes, before any time limit."""
        text = "One clause.\n\n" + "a\n\n" * 400_000
        started = time.monotonic()
        (paragraph,) = split_paragraphs(text)
        assert time.monotonic() - started < 5
        assert paragraph.text == "One clause." + " a" * 400_000

    def test_a_comparison_that_takes_too_long_says_so(
        self, client, auth_headers, monkeypatch
    ):
        monkeypatch.setattr(document_comparison, "MAX_SECONDS", 0)
        left = _upload(client, auth_headers, "a.txt", b"One clause of the first text.")
        right = _upload(client, auth_headers, "b.txt", b"Another clause of the second.")

        response = client.get(
            "/api/documents/compare",
            params={"left": left, "right": right},
            headers=auth_headers,
        )

        assert response.status_code == 422
        assert "too long" in response.json()["message"]


def _upload(client, headers, name, body, content_type="text/plain"):
    data = body.encode() if isinstance(body, str) else body
    response = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": (name, data, content_type)},
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["document_id"]

    deadline = time.time() + 30
    while time.time() < deadline:
        status_body = client.get(
            f"/api/documents/{document_id}/status", headers=headers
        ).json()
        if status_body["status"] in ("completed", "failed"):
            assert status_body["status"] == "completed", status_body
            return document_id
        time.sleep(0.05)
    pytest.fail("document did not finish processing")


class TestComparisonEndpoint:
    def test_compares_two_owned_documents(self, client, auth_headers):
        left = _upload(client, auth_headers, "contract_v1.txt", CONTRACT_V1)
        right = _upload(client, auth_headers, "contract_v2.txt", CONTRACT_V2)

        response = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={"left": left, "right": right},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["left_filename"] == "contract_v1.txt"
        assert body["changes"], "the documents differ"
        assert body["similarity"] < 1.0

    def test_pages_that_could_not_be_read_are_reported(
        self, client, auth_headers, monkeypatch, minimal_pdf_bytes
    ):
        """Equal text is not an equal document when a page of it is missing."""
        import backend.common.helpers as helpers

        # Read in this process, where the patch below applies.
        monkeypatch.setattr(
            "backend.services.document_processor.extract_text_from_file",
            extract_text_from_file,
        )
        clause = "Payment terms are net 30 days from invoice date."
        ids = []
        for failed_pages in ([2], []):
            monkeypatch.setattr(
                helpers,
                "_extract_pdf_sync",
                lambda _path, failed=failed_pages: (
                    {1: clause},
                    1 + len(failed),
                    failed,
                    set(),
                ),
            )
            ids.append(
                _upload(
                    client,
                    auth_headers,
                    f"v{len(ids) + 1}.pdf",
                    minimal_pdf_bytes,
                    "application/pdf",
                )
            )

        params = {"left": ids[0], "right": ids[1]}
        body = client.get(
            "/api/documents/compare", headers=auth_headers, params=params
        ).json()
        assert body["similarity"] == 1.0
        assert body["left_unread_pages"] == [2]
        assert body["right_unread_pages"] == []

        report = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={**params, "fmt": "markdown"},
        ).text
        assert "page(s) 2 of v1.pdf" in report

        status = client.get(f"/api/documents/{ids[0]}/status", headers=auth_headers)
        assert status.json()["ocr_skipped_pages"] == [2]
        export = client.get(f"/api/documents/{ids[0]}/export", headers=auth_headers)
        assert "Page(s) 2 could not be read" in export.text

    def test_the_diff_runs_off_the_event_loop(self, client, auth_headers, monkeypatch):
        """#76: a large diff is CPU-bound and would stall every other request.

        In the shared threads, a few of them would keep every search waiting.
        """
        threads = []

        def spy(left_text, right_text):
            threads.append(threading.current_thread().name)
            return compare_documents(left_text, right_text)

        monkeypatch.setattr(document_comparison, "compare_documents", spy)
        document_id = _upload(client, auth_headers, "threaded.txt", CONTRACT_V1)

        response = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={"left": document_id, "right": document_id},
        )

        assert response.status_code == 200, response.text
        assert threads == ["compare_0"]

    @pytest.mark.asyncio
    async def test_a_user_gets_one_comparison_at_a_time(self, monkeypatch):
        may_end = threading.Event()

        def compare(left_text, _right_text):
            assert left_text == "short" or may_end.wait(10)
            return {"text": left_text}

        monkeypatch.setattr(document_comparison, "compare_documents", compare)
        long = asyncio.create_task(compare_for("ann", "long", ""))
        await asyncio.sleep(0)
        try:
            with pytest.raises(ComparisonRunning) as refusal:
                await compare_for("ann", "short", "")
            assert refusal.value.status_code == 429
            # Nobody else has to wait for it.
            other = await asyncio.wait_for(compare_for("ben", "short", ""), 5)
        finally:
            may_end.set()
        assert (await long, other) == ({"text": "long"}, {"text": "short"})
        assert await compare_for("ann", "short", "") == {"text": "short"}

    @pytest.mark.asyncio
    async def test_a_failed_comparison_does_not_block_the_next(self, monkeypatch):
        monkeypatch.setattr(document_comparison, "MAX_SECONDS", -1)
        for _ in range(2):
            with pytest.raises(ComparisonTooLong):
                await compare_for("ann", "One clause.", "Another clause.")

    def test_the_literal_path_is_not_read_as_a_document_id(self, client, auth_headers):
        """`/compare` must not be matched by `/{document_id}`.

        FastAPI resolves routes in declaration order, so registering this after
        the parameterised route would look up a document called "compare" and
        always 404.
        """
        response = client.get(
            "/api/documents/compare",
            headers=auth_headers,
            params={"left": "missing-a", "right": "missing-b"},
        )

        assert response.status_code == 404
        assert "to compare was not found" in response.json()["detail"]

    def test_another_users_document_cannot_be_compared(
        self, client, auth_headers, admin_headers
    ):
        """Diffing is a read; it must respect the same ownership boundary.

        Both documents are uploaded by the demo user and the comparison is
        attempted as admin. Uploading one *as* admin would test the same
        boundary, but it would also leave the admin account holding an indexed
        document, and two chat tests depend on it having none.
        """
        left = _upload(client, auth_headers, "left.txt", CONTRACT_V1)
        right = _upload(client, auth_headers, "right.txt", CONTRACT_V2)

        response = client.get(
            "/api/documents/compare",
            headers=admin_headers,
            params={"left": left, "right": right},
        )

        # 404, not 403: confirming the id exists would leak it.
        assert response.status_code == 404

    def test_requires_authentication(self, client):
        response = client.get(
            "/api/documents/compare", params={"left": "a", "right": "b"}
        )
        assert response.status_code == 401


class TestComparisonFixesM2:
    """#80: single-newline page boundaries, accurate side pages, pre-slice totals, 409 status."""

    def test_single_newline_before_page_marker_never_merges_pages(self):
        content = (
            "--- Page 1 ---\nFirst page sentence.\n"
            "--- Page 2 ---\nSecond page sentence.\n"
            "--- Page 3 ---\nThird page sentence.\n"
        )
        paragraphs = split_paragraphs(content)
        assert [(p.page, p.text) for p in paragraphs] == [
            (1, "First page sentence."),
            (2, "Second page sentence."),
            (3, "Third page sentence."),
        ]

    def test_added_and_removed_changes_only_set_their_own_side_page(self):
        left = "--- Page 1 ---\nClause A.\n\nClause C.\n"
        right = "--- Page 1 ---\nClause A.\n\nClause B added.\n\nClause C.\n"
        added_diff = compare_documents(left, right)
        added = [c for c in added_diff["changes"] if c["kind"] == "added"]
        assert len(added) == 1
        assert added[0]["left_page"] is None
        assert added[0]["right_page"] == 1

        removed_diff = compare_documents(right, left)
        removed = [c for c in removed_diff["changes"] if c["kind"] == "removed"]
        assert len(removed) == 1
        assert removed[0]["left_page"] == 1
        assert removed[0]["right_page"] is None

    def test_counts_reflect_all_changes_before_max_changes_truncation(self):
        from backend.services.document_comparison import MAX_CHANGES

        n = MAX_CHANGES + 15
        left = "\n\n".join(f"Shared anchor {i}." for i in range(n))
        right = "\n\n".join(
            f"Shared anchor {i}.\n\nInserted clause {i}." for i in range(n)
        )
        result = compare_documents(left, right)
        assert result["truncated"] is True
        assert len(result["changes"]) == MAX_CHANGES
        assert result["added"] == n

    def test_compare_409_detail_uses_enum_value(self, client, app):
        token = app.state.container.auth_service.create_access_token(
            {"sub": "cmp_409_user", "username": "cmp_409", "roles": ["user"]}
        )
        headers = {"Authorization": f"Bearer {token}"}
        left = _upload(client, headers, "ready.txt", CONTRACT_V1)

        # Create an empty-text queued document directly in repo on TestClient's loop
        repo = app.state.container.document_repository
        empty_id = "queued-empty-doc-m2"

        async def _seed():
            await repo.create(
                document_id=empty_id,
                owner_id="cmp_409_user",
                filename="pending.txt",
                size_bytes=10,
                checksum="000",
            )

        client.portal.call(_seed)
        resp = client.get(
            "/api/documents/compare",
            headers=headers,
            params={"left": left, "right": empty_id},
        )
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert "'queued'" in detail
        assert "DocumentStatus." not in detail

        client.delete(f"/api/documents/{left}", headers=headers)
        client.portal.call(lambda: repo.delete(empty_id, owner_id="cmp_409_user"))
