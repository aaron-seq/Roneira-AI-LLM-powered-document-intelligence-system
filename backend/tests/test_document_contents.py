"""Everything written in a file reaches the text, once, and where it belongs.

Text that goes missing without a word makes search and answers wrong, and nobody
can tell.
"""

from __future__ import annotations

import ctypes
import io
import zipfile

import pytest

from backend.common.helpers import (
    TextExtractionError,
    extract_text_from_file,
    iter_pages,
)
from backend.tests.conftest import pdf_with_lines
from backend.tests.test_text_extraction import SCAN_LINES, _render_scan, requires_ocr

#: Pixels of a scanned page of the size that ``_scan_pdf`` makes.
PAGE = (1600, 2070)

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _paragraph(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def _word(path, body: str = "", parts: dict[str, str] | None = None) -> str:
    """A Word file with this XML in its body, and other parts under ``word/``."""
    from docx import Document

    empty = io.BytesIO()
    Document().save(empty)
    kinds = {name: name.rstrip("0123456789.xml") for name in parts or {}}
    with zipfile.ZipFile(empty) as source, zipfile.ZipFile(path, "w") as target:
        for name in source.namelist():
            data = source.read(name).decode("utf-8", "surrogateescape")
            if name == "word/document.xml":
                data = f"<w:document {W}><w:body>{body}</w:body></w:document>"
            elif name == "[Content_Types].xml":
                data = data.replace(
                    "</Types>",
                    "".join(
                        f'<Override PartName="/word/{part}" ContentType="application/'
                        "vnd.openxmlformats-officedocument.wordprocessingml."
                        f'{kind}+xml"/>'
                        for part, kind in kinds.items()
                    )
                    + "</Types>",
                )
            elif name == "word/_rels/document.xml.rels":
                data = data.replace(
                    "</Relationships>",
                    "".join(
                        f'<Relationship Id="own{number}" Target="{part}" Type="http://'
                        "schemas.openxmlformats.org/officeDocument/2006/relationships/"
                        f'{kind}"/>'
                        for number, (part, kind) in enumerate(kinds.items())
                    )
                    + "</Relationships>",
                )
            target.writestr(name, data.encode("utf-8", "surrogateescape"))
        for part, xml in (parts or {}).items():
            target.writestr(f"word/{part}", xml)
    return str(path)


def _scan_pdf(path, pages) -> str:
    """A PDF with a picture on each page and text over it.

    ``pages`` holds the picture, its share of the page's width and height, and the
    lines of text.
    """
    import pypdfium2
    from pypdfium2 import raw

    pdf = pypdfium2.PdfDocument.new()
    for image, share, lines in pages:
        page = pdf.new_page(612, 792)
        data = io.BytesIO()
        image.save(data, "JPEG", quality=95)
        picture = pypdfium2.PdfImage.new(pdf)
        picture.load_jpeg(data, inline=True)
        picture.set_matrix(pypdfium2.PdfMatrix().scale(612 * share, 792 * share))
        page.insert_obj(picture)
        for number, line in enumerate(lines):
            text = raw.FPDFPageObj_NewTextObj(pdf, b"Helvetica", 9)
            letters = (line + "\0").encode("utf-16-le")
            buffer = ctypes.create_string_buffer(letters)
            raw.FPDFText_SetText(text, ctypes.cast(buffer, raw.FPDF_WIDESTRING))
            raw.FPDFPageObj_Transform(text, 1, 0, 0, 1, 60, 60 - 12 * number)
            raw.FPDFPage_InsertObject(page, text)
        page.gen_content()
    pdf.save(str(path))
    return str(path)


@requires_ocr
class TestScans:
    @pytest.mark.asyncio
    async def test_every_page_of_a_tiff_is_read(self, tmp_path):
        first, second, third = (
            _render_scan([f"Section {name} of the lease", *SCAN_LINES[1:]])
            for name in ("alpha", "bravo", "charlie")
        )
        path = tmp_path / "fax.tiff"
        first.save(path, save_all=True, append_images=[second, third])

        text, metadata = await extract_text_from_file(str(path))

        pages = dict(iter_pages(text))
        assert [
            name in pages[n] for n, name in enumerate(("alpha", "bravo", "charlie"), 1)
        ]
        assert "charlie" in pages[3] and "alpha" not in pages[3]
        assert metadata["pages"] == 3
        assert metadata["ocr_pages"] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_a_stamp_does_not_hide_the_scan_under_it(self, tmp_path):
        stamp = "Received by the registry on 3 March 2025"
        path = _scan_pdf(
            tmp_path / "stamped.pdf", [(_render_scan(SCAN_LINES, PAGE), 1, [stamp])]
        )
        text, metadata = await extract_text_from_file(path)

        assert "INV-2025-1001" in text
        assert text.count(stamp) == 1, "the stamp itself is not read a second time"
        assert metadata["ocr_pages"] == [1]
        assert "ocr_skipped_pages" not in metadata

    @pytest.mark.asyncio
    async def test_a_searchable_scan_is_not_read_twice(self, tmp_path):
        path = _scan_pdf(
            tmp_path / "searchable.pdf", [(_render_scan(SCAN_LINES, PAGE), 1, SCAN_LINES)]
        )
        text, metadata = await extract_text_from_file(path)

        assert text.count("INV-2025-1001") == 1
        assert "ocr_pages" not in metadata

    @pytest.mark.asyncio
    async def test_a_page_with_a_logo_is_not_a_scan(self, tmp_path):
        logo = _render_scan(["LOGO WORDS ONLY"], PAGE)
        path = _scan_pdf(
            tmp_path / "letter.pdf", [(logo, 0.3, ["A short letter with a logo on it."])]
        )
        text, _metadata = await extract_text_from_file(path)
        assert "LOGO WORDS" not in text

    @pytest.mark.asyncio
    async def test_a_pdf_of_markup_alone_has_no_text(self, tmp_path):
        """OCR reads the tags again, and they are not text the second time either."""
        path = tmp_path / "markup.pdf"
        path.write_bytes(pdf_with_lines([(700, "<b></b>")], size=14))
        with pytest.raises(TextExtractionError, match="No text could be read"):
            await extract_text_from_file(str(path))


class TestWordFiles:
    @pytest.mark.asyncio
    async def test_text_in_containers_is_read_in_order(self, tmp_path):
        """Forms, text boxes, tables in cells, and links hold text too."""
        cell = "<w:tc>{}</w:tc>".format
        nested = f"<w:tbl><w:tr>{cell(_paragraph('INNER CELL'))}</w:tr></w:tbl>"
        box = f"<w:txbxContent>{_paragraph('BOXED NOTE')}</w:txbxContent>"
        copy = "http://schemas.openxmlformats.org/markup-compatibility/2006"
        path = _word(
            tmp_path / "form.docx",
            _paragraph("OPENING LINE")
            + f"<w:sdt><w:sdtContent>{_paragraph('CONTROL BLOCK')}</w:sdtContent></w:sdt>"
            + "<w:p><w:r><w:t>Tenant: </w:t></w:r><w:sdt><w:sdtContent><w:r><w:t>"
            "INLINE FIELD</w:t></w:r></w:sdtContent></w:sdt></w:p>"
            + f"<w:tbl><w:tr>{cell(_paragraph('OUTER CELL') + nested)}"
            f"{cell(_paragraph('SECOND CELL'))}</w:tr></w:tbl>"
            + f'<w:p><w:r><mc:AlternateContent xmlns:mc="{copy}"><mc:Choice>{box}'
            f"</mc:Choice><mc:Fallback>{box}</mc:Fallback></mc:AlternateContent></w:r></w:p>"
            + _paragraph("CLOSING LINE"),
        )
        text, metadata = await extract_text_from_file(path)

        expected = [
            "OPENING LINE",
            "CONTROL BLOCK",
            "Tenant: INLINE FIELD",
            "OUTER CELL",
            "INNER CELL",
            "SECOND CELL",
            "BOXED NOTE",
            "CLOSING LINE",
        ]
        assert [text.count(part) for part in expected] == [1] * len(expected)
        assert sorted(expected, key=text.index) == expected
        assert metadata["tables"] == 2

    @pytest.mark.asyncio
    async def test_headers_footers_and_notes_come_last(self, tmp_path):
        path = _word(
            tmp_path / "letter.docx",
            _paragraph("The body."),
            {
                "header1.xml": f"<w:hdr {W}>{_paragraph('CONTRACT 4711')}</w:hdr>",
                "header2.xml": f"<w:hdr {W}>{_paragraph('CONTRACT 4711')}</w:hdr>",
                "footer1.xml": f"<w:ftr {W}>{_paragraph('CONFIDENTIAL')}</w:ftr>",
                "footnotes.xml": f"<w:footnotes {W}><w:footnote>"
                f"{_paragraph('Excluding tax.')}</w:footnote></w:footnotes>",
            },
        )
        text, _metadata = await extract_text_from_file(path)
        assert text.split("\n\n") == [
            "The body.",
            "CONTRACT 4711",
            "CONFIDENTIAL",
            "Excluding tax.",
        ]

    @pytest.mark.asyncio
    async def test_a_merged_cell_is_read_once(self, tmp_path):
        from docx import Document

        document = Document()
        table = document.add_table(rows=3, cols=3)
        table.cell(0, 0).merge(table.cell(2, 2)).text = "MERGED CELL"
        path = tmp_path / "merged.docx"
        document.save(str(path))

        text, _metadata = await extract_text_from_file(str(path))
        assert text.count("MERGED CELL") == 1

    @pytest.mark.asyncio
    async def test_deleted_text_is_left_out(self, tmp_path):
        path = _word(
            tmp_path / "tracked.docx",
            "<w:p><w:r><w:t>Rent is </w:t></w:r><w:del><w:r><w:delText>800</w:delText>"
            "</w:r></w:del><w:ins><w:r><w:t>900</w:t></w:r></w:ins></w:p>",
        )
        text, _metadata = await extract_text_from_file(path)
        assert text == "Rent is 900"


class TestTextFiles:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
    async def test_a_byte_order_mark_names_the_encoding(self, tmp_path, encoding):
        path = tmp_path / "note.txt"
        path.write_bytes("Miete für Łódź: 900 €".encode(encoding))
        text, metadata = await extract_text_from_file(str(path))
        assert text == "Miete für Łódź: 900 €"
        assert "unreadable_characters" not in metadata

    @pytest.mark.asyncio
    async def test_big_endian_utf_16(self, tmp_path):
        path = tmp_path / "note.txt"
        path.write_bytes(b"\xfe\xff" + "Miete für Łódź".encode("utf-16-be"))
        assert (await extract_text_from_file(str(path)))[0] == "Miete für Łódź"

    @pytest.mark.asyncio
    async def test_a_damaged_byte_does_not_garble_the_rest(self, tmp_path):
        """One bad byte used to turn every accent of the file into two characters."""
        path = tmp_path / "note.txt"
        path.write_bytes("Prüfung für Müller, Köln".encode() + b"\xff end")
        text, metadata = await extract_text_from_file(str(path))
        assert text == "Prüfung für Müller, Köln\ufffd end"
        assert metadata["unreadable_characters"] == 1

    @pytest.mark.asyncio
    async def test_a_zero_character_is_left_out(self, tmp_path):
        """PostgreSQL refuses it, so the whole document would fail."""
        path = tmp_path / "note.txt"
        path.write_bytes(b"Rent\x00 is 900.")
        assert (await extract_text_from_file(str(path)))[0] == "Rent is 900."


class TestPageMarkersInText:
    """A line of the file that looks like our page marker is a line of the file."""

    LINES = "First clause.\n--- Page 99 ---\nSecond clause."

    @pytest.mark.asyncio
    async def test_in_a_text_file(self, tmp_path):
        path = tmp_path / "note.txt"
        path.write_text(self.LINES)
        text, _metadata = await extract_text_from_file(str(path))
        assert [number for number, _body in iter_pages(text)] == [None]
        assert "Page 99 ---" in text

    @pytest.mark.asyncio
    async def test_in_a_word_file(self, tmp_path):
        path = _word(
            tmp_path / "note.docx", "".join(map(_paragraph, self.LINES.split("\n")))
        )
        text, _metadata = await extract_text_from_file(path)
        assert [number for number, _body in iter_pages(text)] == [None]

    @pytest.mark.asyncio
    async def test_in_a_pdf(self, tmp_path):
        path = tmp_path / "note.pdf"
        path.write_bytes(
            pdf_with_lines(
                [(700 - 14 * n, line) for n, line in enumerate(self.LINES.split("\n"))]
            )
        )
        text, _metadata = await extract_text_from_file(str(path))
        assert [number for number, _body in iter_pages(text)] == [1]


@pytest.mark.asyncio
async def test_a_page_is_let_go_after_it_was_read(
    tmp_path, monkeypatch, minimal_pdf_bytes
):
    """All pages of a long PDF at once can take several gigabytes."""
    import backend.common.helpers as helpers

    seen = []
    read = helpers._pdf_page_text
    monkeypatch.setattr(
        helpers, "_pdf_page_text", lambda page: seen.append(page) or read(page)
    )
    path = tmp_path / "report.pdf"
    path.write_bytes(minimal_pdf_bytes)
    await extract_text_from_file(str(path))
    assert seen and not [page for page in seen if hasattr(page, "_objects")]
