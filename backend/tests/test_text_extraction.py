"""Text extraction, and what happens when it fails.

An error returned as the document's text would be indexed, found by a search and
cited in an answer as though it were content. A failure must fail.
"""

from __future__ import annotations

import sys
import threading
import time

import pytest

from backend.common.helpers import TextExtractionError, extract_text_from_file
from backend.common.ocr import ocr_availability, ocr_is_available

#: OCR needs the tesseract *binary*, which is a system package. Where it is
#: absent these tests skip rather than fail — but CI installs it, so the
#: scanned-document path is genuinely exercised there.
requires_ocr = pytest.mark.skipif(
    not ocr_is_available(),
    reason=f"tesseract is not available: {ocr_availability()[1]}",
)


def _render_scan(lines, size=(1600, 700)):
    """Build a page image the way a scanner would: black text, no text layer."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, "white")
    y = 60
    for line in lines:
        # The default PIL font is small; draw then upscale so tesseract sees
        # glyphs at a realistic size.
        strip = Image.new("RGB", (900, 40), "white")
        ImageDraw.Draw(strip).text((5, 10), line, fill="black")
        image.paste(strip.resize((1400, 62)), (80, y))
        y += 110
    return image


SCAN_LINES = [
    "ACME CORPORATION INVOICE",
    "Invoice Number: INV-2025-1001",
    "Total Amount Due: 12480.00 USD",
]


def _wait(client, headers, document_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/documents/{document_id}/status", headers=headers).json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    pytest.fail("document did not finish processing")


class TestExtractionSucceeds:
    @pytest.mark.asyncio
    async def test_reads_a_plain_text_file(self, tmp_path):
        path = tmp_path / "note.txt"
        path.write_text("Quarterly revenue was 4.2 million dollars.")

        text, metadata = await extract_text_from_file(str(path))

        assert "Quarterly revenue" in text
        assert metadata["word_count"] == 6
        assert metadata["file_type"] == ".txt"

    @pytest.mark.asyncio
    async def test_falls_back_when_utf8_decoding_fails(self, tmp_path):
        """One bad byte should not cost the whole document."""
        path = tmp_path / "legacy.txt"
        path.write_bytes(b"Caf\xe9 receipt total 12.00")

        text, _ = await extract_text_from_file(str(path))
        assert "receipt total" in text

    @pytest.mark.asyncio
    async def test_windows_1252_punctuation_survives(self, tmp_path):
        """latin-1 maps curly quotes and the euro sign to control characters."""
        path = tmp_path / "word.txt"
        path.write_bytes(b"\x93Net 30\x94 \x96 \x80100")

        text, _ = await extract_text_from_file(str(path))
        assert text == "\u201cNet 30\u201d \u2013 \u20ac100"

    @pytest.mark.asyncio
    async def test_a_byte_that_no_encoding_has_is_counted(self, tmp_path):
        path = tmp_path / "damaged.txt"
        path.write_bytes(b"The rent is \x81 dollars.")

        text, metadata = await extract_text_from_file(str(path))
        assert text == "The rent is \ufffd dollars."
        assert metadata["unreadable_characters"] == 1

    @pytest.mark.asyncio
    async def test_pdf_pages_are_marked_for_citation(self, tmp_path, minimal_pdf_bytes):
        path = tmp_path / "report.pdf"
        path.write_bytes(minimal_pdf_bytes)

        text, metadata = await extract_text_from_file(str(path))

        assert "--- Page 1 ---" in text, "page markers drive citation page numbers"
        assert metadata["pages"] == 1


class TestInlineMarkupIsStripped:
    """Literal `<b>` in a text layer is a generator artefact, not content.

    PDF writers that take marked-up paragraphs (ReportLab, wkhtmltopdf) emit
    the tags into the page when a style is missing. All ten bundled invoice
    samples carry `<b>TOTAL DUE: ...</b>` in their text layer, which flowed
    into summaries, search results and Markdown exports.
    """

    def test_formatting_tags_are_removed(self):
        from backend.common.helpers import _normalise_whitespace

        cleaned = _normalise_whitespace("<b>TOTAL DUE: $8385.00</b>\n<i>Net 30</i><br/>")

        assert "<b>" not in cleaned and "</b>" not in cleaned
        assert "<i>" not in cleaned and "<br/>" not in cleaned
        assert "TOTAL DUE: $8385.00" in cleaned, "the content itself must survive"
        assert "Net 30" in cleaned

    def test_other_tags_are_left_alone(self):
        """Only a closed list of inline formatting tags is stripped.

        A document *about* markup keeps its content. A general tag stripper
        would quietly delete the subject matter of a technical document.
        """
        from backend.common.helpers import _normalise_whitespace

        cleaned = _normalise_whitespace(
            "Wrap the body in <div> and avoid <script> in templates."
        )

        assert "<div>" in cleaned
        assert "<script>" in cleaned

    @pytest.mark.asyncio
    async def test_the_bundled_invoice_samples_are_clean(self):
        """Verified against the real files, since that is where it was found."""
        text, _ = await extract_text_from_file("docs/samples/INV-2025-1001.pdf")

        assert "<b>" not in text
        assert "TOTAL DUE" in text

    @pytest.mark.asyncio
    async def test_a_plain_text_file_is_left_exactly_as_written(self, tmp_path):
        """Normalisation applies to generated formats, not to literal text.

        PDF and DOCX come out of tools that inject markup. A `.txt` file is
        what somebody typed, so rewriting it would be editing their document
        rather than repairing an extraction artefact.
        """
        path = tmp_path / "snippet.txt"
        path.write_text("Use <b> for bold in legacy HTML.")

        text, _ = await extract_text_from_file(str(path))

        assert "<b>" in text


class TestOCR:
    """Scanned documents must become searchable, and say that they were OCR'd."""

    def test_availability_is_reported_with_a_reason(self):
        """Degraded modes are explicit here, as with embeddings and the LLM."""
        available, reason = ocr_availability()
        assert isinstance(available, bool)
        assert reason, "an unavailable engine must say why"

    @requires_ocr
    @pytest.mark.asyncio
    async def test_reads_an_image_only_pdf(self, tmp_path):
        """A real scan: rasterised text, no text layer whatsoever."""
        path = tmp_path / "scanned.pdf"
        _render_scan(SCAN_LINES).save(str(path), "PDF", resolution=200.0)

        text, metadata = await extract_text_from_file(str(path))

        assert "ACME" in text.upper()
        assert "12480" in text
        assert metadata["ocr_pages"] == [1], "the OCR'd page must be recorded"
        assert metadata["ocr_engine"]

    @requires_ocr
    @pytest.mark.asyncio
    async def test_ocr_text_still_carries_page_markers(self, tmp_path):
        """Without the marker an OCR'd page cannot be cited."""
        path = tmp_path / "scanned.pdf"
        _render_scan(SCAN_LINES).save(str(path), "PDF", resolution=200.0)

        text, _ = await extract_text_from_file(str(path))

        assert "--- Page 1 ---" in text

    @requires_ocr
    @pytest.mark.asyncio
    async def test_reads_an_uploaded_image(self, tmp_path):
        path = tmp_path / "receipt.png"
        _render_scan(SCAN_LINES).save(str(path))

        text, metadata = await extract_text_from_file(str(path))

        assert "ACME" in text.upper()
        assert metadata["ocr_pages"] == [1]
        assert metadata["pages"] == 1

    @pytest.mark.asyncio
    async def test_a_pdf_with_a_text_layer_is_not_ocred(
        self, tmp_path, minimal_pdf_bytes
    ):
        """OCR is the expensive path; it must not run when text is present."""
        path = tmp_path / "native.pdf"
        path.write_bytes(minimal_pdf_bytes)

        text, metadata = await extract_text_from_file(str(path))

        assert "Zephyr" in text
        assert "ocr_pages" not in metadata

    @pytest.mark.asyncio
    async def test_a_scan_without_ocr_explains_itself(self, tmp_path, monkeypatch):
        """With OCR off, the failure names the reason instead of being generic."""
        import backend.common.helpers as helpers

        monkeypatch.setattr(
            helpers,
            "ocr_availability",
            lambda: (False, "OCR is disabled (ENABLE_OCR=false)."),
        )
        path = tmp_path / "receipt.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

        with pytest.raises(TextExtractionError) as excinfo:
            await extract_text_from_file(str(path))

        assert "ENABLE_OCR" in str(excinfo.value)


class TestExtractionFailsLoudly:
    @pytest.mark.asyncio
    async def test_unsupported_extension_raises(self, tmp_path):
        path = tmp_path / "archive.zip"
        path.write_bytes(b"PK\x03\x04 not a document")

        with pytest.raises(TextExtractionError, match="not a supported"):
            await extract_text_from_file(str(path))

    @pytest.mark.asyncio
    async def test_an_unreadable_image_is_rejected_rather_than_faked(self, tmp_path):
        """A placeholder must never be indexed as the text of the document.

        This file is not a decodable image, so it fails whether or not OCR is
        installed — but it must fail with a reason, never as empty content.
        """
        path = tmp_path / "scan.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

        with pytest.raises(TextExtractionError) as excinfo:
            await extract_text_from_file(str(path))

        message = str(excinfo.value)
        assert "OCR" in message, "the message should say why, not just fail"

    @pytest.mark.asyncio
    async def test_an_empty_document_raises(self, tmp_path):
        path = tmp_path / "blank.txt"
        path.write_text("   \n\n  ")

        with pytest.raises(TextExtractionError, match="No text could be read"):
            await extract_text_from_file(str(path))

    @pytest.mark.asyncio
    async def test_a_corrupt_pdf_raises(self, tmp_path):
        path = tmp_path / "broken.pdf"
        path.write_bytes(b"%PDF-1.4\nthis is not actually a pdf structure")

        with pytest.raises(TextExtractionError):
            await extract_text_from_file(str(path))

    @pytest.mark.asyncio
    async def test_failure_messages_never_masquerade_as_content(self, tmp_path):
        """No error text may be returned as document text."""
        path = tmp_path / "archive.zip"
        path.write_bytes(b"PK\x03\x04")

        try:
            text, _ = await extract_text_from_file(str(path))
        except TextExtractionError:
            return  # correct behaviour

        pytest.fail(
            f"extraction returned text instead of raising; this string would "
            f"have been indexed and cited: {text[:80]!r}"
        )


class TestFailedDocumentsAreNotSearchable:
    """End-to-end: a document that fails extraction must not enter the index."""

    def test_an_unreadable_document_is_marked_failed(self, client, auth_headers):
        response = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            # A valid PNG by content type, so upload validation accepts it;
            # extraction is what must reject it.
            files={
                "file": ("scan.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 128, "image/png")
            },
        )
        assert response.status_code == 202
        document_id = response.json()["document_id"]

        final = _wait(client, auth_headers, document_id)
        assert final["status"] == "failed"
        assert final["chunk_count"] == 0

    def test_a_failed_document_explains_why(self, client, auth_headers):
        response = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            files={
                "file": ("photo.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 128, "image/png")
            },
        )
        final = _wait(client, auth_headers, response.json()["document_id"])

        assert final["status"] == "failed"
        assert final.get("error"), "a failed document must say what went wrong"
        assert "OCR" in final["error"]

    def test_the_failure_text_is_not_retrievable(self, client, auth_headers):
        """Searching for the error message must not return the failed document."""
        response = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            files={
                "file": ("img.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 128, "image/png")
            },
        )
        document_id = response.json()["document_id"]
        _wait(client, auth_headers, document_id)

        search = client.post(
            "/api/search",
            headers=auth_headers,
            json={"query": "OCR not enabled image", "top_k": 10, "min_score": 0.0},
        )
        returned = {r["document_id"] for r in search.json()["results"]}
        assert document_id not in returned


class TestAsyncExtractionAndGuards:
    """#76: async extraction offloading, docx ZIP guards, OCR bounds & dynamic checks."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("extension", ["pdf", "docx"])
    async def test_reading_a_file_leaves_the_event_loop_free(
        self, tmp_path, minimal_pdf_bytes, monkeypatch, extension
    ):
        """The library that parses the file must not run on the loop's thread."""
        import docx
        import pdfplumber

        path = tmp_path / f"zephyr.{extension}"
        if extension == "pdf":
            path.write_bytes(minimal_pdf_bytes)
            owner = pdfplumber
        else:
            document = docx.Document()
            document.add_paragraph("Zephyr clause.")
            document.save(path)
            owner = docx.package.Package

        threads = []
        real_open = owner.open

        def spy(*args, **kwargs):
            threads.append(threading.current_thread())
            return real_open(*args, **kwargs)

        monkeypatch.setattr(owner, "open", spy)
        text, _ = await extract_text_from_file(str(path))

        assert "Zephyr" in text
        assert threads and threading.current_thread() not in threads

    @pytest.mark.asyncio
    async def test_docx_rejects_bad_zip_with_text_extraction_error(self, tmp_path):
        bad_docx = tmp_path / "corrupt.docx"
        bad_docx.write_bytes(b"not a zip archive at all")

        with pytest.raises(TextExtractionError, match="could not be opened"):
            await extract_text_from_file(str(bad_docx))

    @pytest.mark.asyncio
    async def test_docx_rejects_zip_bomb_entry_count(self, tmp_path, monkeypatch):
        import zipfile
        from types import SimpleNamespace

        docx_path = tmp_path / "many.docx"
        with zipfile.ZipFile(docx_path, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")

        monkeypatch.setattr(
            zipfile.ZipFile,
            "infolist",
            lambda _self: [SimpleNamespace(file_size=10) for _ in range(10_001)],
        )

        with pytest.raises(TextExtractionError, match="entries"):
            await extract_text_from_file(str(docx_path))

    @pytest.mark.asyncio
    async def test_docx_rejects_zip_bomb_uncompressed_size(self, tmp_path, monkeypatch):
        import zipfile
        from types import SimpleNamespace

        docx_path = tmp_path / "huge.docx"
        with zipfile.ZipFile(docx_path, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")

        monkeypatch.setattr(
            zipfile.ZipFile,
            "infolist",
            lambda _self: [SimpleNamespace(file_size=101 * 1024 * 1024)],
        )

        with pytest.raises(TextExtractionError, match="uncompressed"):
            await extract_text_from_file(str(docx_path))

    @pytest.mark.asyncio
    async def test_docx_with_understated_zip_sizes_is_rejected(self, tmp_path):
        """A header claiming 12 bytes over a larger stream must fail, not be believed."""
        import struct
        import zipfile

        docx_path = tmp_path / "forged.docx"
        with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", b"A" * 1_000_000)

        raw = bytearray(docx_path.read_bytes())
        struct.pack_into("<I", raw, 22, 12)  # local header: uncompressed size
        struct.pack_into("<I", raw, raw.rfind(b"PK\x01\x02") + 24, 12)  # central dir
        docx_path.write_bytes(bytes(raw))

        with pytest.raises(TextExtractionError, match="could not be opened"):
            await extract_text_from_file(str(docx_path))

    def test_ocr_availability_reflects_settings_and_pypdfium2(self, monkeypatch):
        import backend.common.ocr as ocr_mod
        from backend.core.config import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "enable_ocr", False)
        ok, reason = ocr_mod.ocr_availability()
        assert ok is False
        assert "ENABLE_OCR=false" in reason

        monkeypatch.setattr(settings, "enable_ocr", True)
        monkeypatch.setattr(ocr_mod, "pypdfium2", None)
        ok2, reason2 = ocr_mod.ocr_availability()
        assert ok2 is False
        assert "pypdfium2" in reason2

    @pytest.mark.asyncio
    async def test_scanned_pdf_without_ocr_cites_unavailable_reason(
        self, tmp_path, monkeypatch
    ):
        import backend.common.helpers as helpers

        pdf_path = tmp_path / "scan_only.pdf"
        # Minimal valid single-page PDF with empty contents
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n"
            b"xref\n0 4\n0000000000 65535 f \n"
            b"0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
            b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF\n"
        )
        pdf_path.write_bytes(pdf_bytes)

        monkeypatch.setattr(
            helpers,
            "ocr_availability",
            lambda: (False, "OCR is disabled (ENABLE_OCR=false)."),
        )

        with pytest.raises(TextExtractionError, match="ENABLE_OCR=false"):
            await extract_text_from_file(str(pdf_path))

    @pytest.mark.asyncio
    async def test_a_markup_only_text_layer_counts_as_a_scan(
        self, tmp_path, minimal_pdf_bytes, monkeypatch
    ):
        """#74: `<b></b>` is an empty page, not a document with zero chunks."""
        import backend.common.helpers as helpers

        pdf_path = tmp_path / "markup.pdf"
        phrase = b"Zephyr platform migration report"
        pdf_path.write_bytes(
            minimal_pdf_bytes.replace(phrase, (b"<b></b>" * 4).ljust(len(phrase)))
        )

        monkeypatch.setattr(helpers, "ocr_availability", lambda: (False, "no OCR here"))
        with pytest.raises(TextExtractionError, match="no OCR here"):
            await extract_text_from_file(str(pdf_path))

    @pytest.mark.asyncio
    async def test_an_oversized_image_is_refused_by_name(self, tmp_path, monkeypatch):
        """#76: the pixel cap rejects, rather than warning or blaming the content."""
        import struct
        import zlib

        import backend.common.helpers as helpers
        import backend.common.ocr as ocr_mod

        monkeypatch.setattr(helpers, "ocr_availability", lambda: (True, "tesseract"))
        monkeypatch.setattr(ocr_mod, "ocr_is_available", lambda: True)

        # Header only: the declared size is what has to be refused.
        width = 10_000
        height = ocr_mod.MAX_IMAGE_PIXELS // width + 1
        ihdr = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
        path = tmp_path / "huge.png"
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + struct.pack(">I", 13)
            + ihdr
            + struct.pack(">I", zlib.crc32(ihdr))
            + struct.pack(">I", 0)
            + b"IDAT"
            + struct.pack(">I", zlib.crc32(b"IDAT"))
        )

        with pytest.raises(TextExtractionError, match="too large"):
            await extract_text_from_file(str(path))

    @pytest.mark.asyncio
    async def test_a_parser_error_does_not_expose_the_storage_path(self, tmp_path):
        """#86: python-docx names the file it was given; the uploader sees this text."""
        import zipfile

        from docx import Document

        word_path = tmp_path / "word.docx"
        Document().save(str(word_path))
        renamed = tmp_path / "renamed_workbook.docx"
        with zipfile.ZipFile(word_path) as src, zipfile.ZipFile(renamed, "w") as dst:
            for item in src.namelist():
                body = src.read(item)
                if item == "[Content_Types].xml":
                    body = body.replace(
                        b"wordprocessingml.document.main", b"spreadsheetml.sheet.main"
                    )
                dst.writestr(item, body)

        with pytest.raises(TextExtractionError, match="could not be opened") as excinfo:
            await extract_text_from_file(str(renamed))
        assert "renamed_workbook" not in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_ocr_skipped_pages_propagated_when_over_limit(
        self, tmp_path, monkeypatch
    ):
        import backend.common.helpers as helpers
        from backend.common.ocr import MAX_OCR_PAGES

        total = MAX_OCR_PAGES + 3
        monkeypatch.setattr(
            helpers,
            "_extract_pdf_sync",
            lambda _path: (dict.fromkeys(range(1, total + 1), ""), total, [], set()),
        )
        monkeypatch.setattr(helpers, "ocr_availability", lambda: (True, "tesseract 5.0"))

        async def fake_ocr(_path, page_numbers, _pictures_only):
            return {p: f"Recovered text on page {p}" for p in page_numbers}

        monkeypatch.setattr(helpers, "ocr_pdf_pages", fake_ocr)

        fake_pdf = tmp_path / "many_scans.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4\n")
        _text, metadata = await helpers.extract_text_from_file(str(fake_pdf))

        assert metadata["ocr_skipped_pages"] == [
            MAX_OCR_PAGES + 1,
            MAX_OCR_PAGES + 2,
            MAX_OCR_PAGES + 3,
        ]

        # The upload page reads it from the status, so it has to survive the response model.
        from backend.core.models import Document, DocumentStatus
        from backend.models.responses import DocumentStatusResponse

        document = Document(
            id="d", status=DocumentStatus.COMPLETED, progress=100, doc_metadata=metadata
        )
        document.chunk_count = document.size_bytes = 0
        document.embeddings_are_real = False
        response = DocumentStatusResponse(**document.to_status_dict())
        assert response.ocr_skipped_pages == metadata["ocr_skipped_pages"]


class TestPagesThatWereNotRead:
    """One list names every page whose text is missing, whatever the cause."""

    BODY = "Zephyr platform migration report, page one."

    def _pdf(self, monkeypatch, tmp_path, pages, failed):
        """A PDF whose text layers are ``pages`` and whose ``failed`` pages raise."""
        import backend.common.helpers as helpers

        monkeypatch.setattr(
            helpers,
            "_extract_pdf_sync",
            lambda _path: (dict(pages), len(pages) + len(failed), list(failed), set()),
        )
        path = tmp_path / "mixed.pdf"
        path.write_bytes(b"%PDF-1.4\n")
        return str(path)

    @pytest.mark.asyncio
    async def test_a_page_ocr_could_not_read_is_listed_and_a_blank_one_is_not(
        self, tmp_path, monkeypatch
    ):
        import backend.common.helpers as helpers

        async def fake_ocr(_path, _pages, _pictures_only):
            # Page 3 is blank and page 4 made tesseract fail.
            return {2: "Recovered text", 3: ""}

        monkeypatch.setattr(helpers, "ocr_availability", lambda: (True, "tesseract 5"))
        monkeypatch.setattr(helpers, "ocr_pdf_pages", fake_ocr)
        path = self._pdf(monkeypatch, tmp_path, {1: self.BODY, 2: "", 3: "", 4: ""}, [5])

        text, metadata = await extract_text_from_file(path)

        assert metadata["ocr_skipped_pages"] == [4, 5]
        assert metadata["ocr_pages"] == [2]
        assert "Page 3" not in text

    @pytest.mark.asyncio
    async def test_without_ocr_every_unread_page_is_listed_once_in_order(
        self, tmp_path, monkeypatch
    ):
        import backend.common.helpers as helpers

        monkeypatch.setattr(helpers, "ocr_availability", lambda: (False, "OCR is off"))
        path = self._pdf(monkeypatch, tmp_path, {1: self.BODY, 3: "", 4: ""}, [2])

        _text, metadata = await extract_text_from_file(path)
        assert metadata["ocr_skipped_pages"] == [2, 3, 4]

    @pytest.mark.asyncio
    async def test_ocr_that_fails_outright_keeps_the_pages_that_have_text(
        self, tmp_path, monkeypatch
    ):
        import backend.common.helpers as helpers

        async def broken_ocr(_path, _pages, _pictures_only):
            raise RuntimeError("Failed to load document")

        monkeypatch.setattr(helpers, "ocr_availability", lambda: (True, "tesseract 5"))
        monkeypatch.setattr(helpers, "ocr_pdf_pages", broken_ocr)
        path = self._pdf(monkeypatch, tmp_path, {1: self.BODY, 2: ""}, [])

        text, metadata = await extract_text_from_file(path)
        assert self.BODY in text
        assert metadata["ocr_skipped_pages"] == [2]

    @pytest.mark.parametrize("name", ["scan.pdf", "scan.png"])
    def test_a_refused_scan_keeps_the_reason_and_the_pages(
        self, client, auth_headers, tmp_path, monkeypatch, name
    ):
        from backend.core.config import get_settings

        monkeypatch.setattr(get_settings(), "enable_ocr", False)
        path = tmp_path / name
        _render_scan(SCAN_LINES).save(path)
        document_id = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            files={"file": (name, path.read_bytes())},
        ).json()["document_id"]

        assert _wait(client, auth_headers, document_id)["status"] == "failed"
        detail = client.get(f"/api/documents/{document_id}", headers=auth_headers).json()
        metadata = detail["result"]["metadata"]
        assert "ENABLE_OCR=false" in metadata["ocr_unavailable_reason"]
        assert detail["ocr_skipped_pages"] == ([1] if name == "scan.pdf" else [])

    @pytest.mark.asyncio
    async def test_a_fully_read_document_lists_nothing(self, tmp_path, monkeypatch):
        path = self._pdf(monkeypatch, tmp_path, {1: self.BODY}, [])
        _text, metadata = await extract_text_from_file(path)
        assert "ocr_skipped_pages" not in metadata

    @pytest.mark.asyncio
    async def test_an_image_ocr_fails_on_is_not_called_empty(self, tmp_path, monkeypatch):
        image_module = pytest.importorskip("PIL.Image")
        import backend.common.helpers as helpers_mod
        import backend.common.ocr as ocr_mod

        path = tmp_path / "scan.png"
        image_module.new("L", (50, 50), 255).save(path)
        monkeypatch.setattr(helpers_mod, "ocr_availability", lambda: (True, "tesseract"))
        monkeypatch.setattr(ocr_mod, "ocr_is_available", lambda: True)

        def time_out(_image):
            raise RuntimeError("Tesseract process timeout")

        monkeypatch.setattr(ocr_mod, "_image_to_text", time_out)
        with pytest.raises(TextExtractionError, match="could not read this image"):
            await extract_text_from_file(str(path))

        monkeypatch.setattr(ocr_mod, "_image_to_text", lambda _image: "")
        with pytest.raises(TextExtractionError, match="found no readable text"):
            await extract_text_from_file(str(path))

    @requires_ocr
    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["pdf", "tiff"])
    async def test_pages_that_ocr_fails_on_are_not_called_empty(
        self, tmp_path, monkeypatch, kind
    ):
        """One blank page, then two that take too long."""
        import backend.common.ocr as ocr_mod

        path = tmp_path / f"scan.{kind}"
        page = _render_scan(SCAN_LINES)
        page.save(path, save_all=True, append_images=[page, page])
        replies = iter([""])

        def blank_then_time_out(_image):
            try:
                return next(replies)
            except StopIteration:
                raise RuntimeError("Tesseract process timeout") from None

        monkeypatch.setattr(ocr_mod, "_image_to_text", blank_then_time_out)
        with pytest.raises(TextExtractionError, match="could not read 2 of its pages"):
            await extract_text_from_file(str(path))

    @staticmethod
    def _blank_pdf(tmp_path, sides):
        """A PDF with one empty square page per entry of ``sides``, in points."""
        pdfium = pytest.importorskip("pypdfium2")
        document = pdfium.PdfDocument.new()
        for side in sides:
            document.new_page(side, side)
        path = tmp_path / "pages.pdf"
        document.save(str(path))
        return str(path)

    @pytest.mark.asyncio
    async def test_a_page_is_rendered_within_the_pixel_limit_or_not_at_all(
        self, tmp_path, monkeypatch
    ):
        import backend.common.ocr as ocr_mod

        monkeypatch.setattr(ocr_mod, "ocr_is_available", lambda: True)
        monkeypatch.setattr(ocr_mod, "MAX_IMAGE_PIXELS", 1_000_000)
        rendered = []

        def read(image):
            rendered.append(image.size)
            return "text"

        monkeypatch.setattr(ocr_mod, "_image_to_text", read)
        # At 300 DPI: within the limit, over it, and too large for 100 DPI.
        path = self._blank_pdf(tmp_path, [144, 432, 1440])
        assert set(await ocr_mod.ocr_pdf_pages(path, [1, 2, 3])) == {1, 2}

        assert rendered[0] == (600, 600), "a normal page keeps its full quality"
        assert rendered[1][0] * rendered[1][1] <= 1_010_000
        assert len(rendered) == 2

    @pytest.mark.skipif(sys.platform == "win32", reason="runs a script by its first line")
    @pytest.mark.asyncio
    async def test_a_page_that_takes_too_long_is_given_up(self, tmp_path, monkeypatch):
        pytesseract = pytest.importorskip("pytesseract")
        import backend.common.ocr as ocr_mod

        slow = tmp_path / "tesseract"
        slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
        slow.chmod(0o755)

        monkeypatch.setattr(ocr_mod, "ocr_is_available", lambda: True)
        monkeypatch.setattr(ocr_mod, "OCR_TIMEOUT_SECONDS", 1, raising=False)
        monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", str(slow))
        path = self._blank_pdf(tmp_path, [100])
        started = time.monotonic()
        assert await ocr_mod.ocr_pdf_pages(path, [1]) == {}
        assert time.monotonic() - started < 20

    @pytest.mark.asyncio
    async def test_ocr_tells_a_blank_page_from_one_that_failed(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("pypdfium2")
        import backend.common.ocr as ocr_mod

        pages = [_render_scan([], size=(200, 100)) for _ in range(2)]
        path = tmp_path / "scan.pdf"
        pages[0].save(path, "PDF", save_all=True, append_images=pages[1:])

        calls = []

        def read(_image):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("Error opening data file eng.traineddata")
            return ""

        monkeypatch.setattr(ocr_mod, "ocr_is_available", lambda: True)
        monkeypatch.setattr(ocr_mod, "_image_to_text", read)
        assert await ocr_mod.ocr_pdf_pages(str(path), [1, 2]) == {2: ""}
