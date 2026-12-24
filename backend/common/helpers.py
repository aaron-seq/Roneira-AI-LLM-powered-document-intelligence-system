"""Text extraction from uploaded documents.

Extraction failures raise ``TextExtractionError``. An error returned as text
would be indexed, found by a search and cited in an answer.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiofiles

from backend.common.ocr import (
    MAX_OCR_PAGES,
    MIN_CHARS_FOR_TEXT_LAYER,
    ocr_availability,
    ocr_image_file,
    ocr_pdf_pages,
)

try:
    import pdfplumber
except ImportError:  # pragma: no cover - optional dependency
    pdfplumber = None

try:
    from docx import Document as DocxDocument
except ImportError:  # pragma: no cover - optional dependency
    DocxDocument = None

logger = logging.getLogger(__name__)

#: A gap between two lines of a PDF above this share of their height separates
#: paragraphs. Single-spaced lines are about 0.2 apart.
PARAGRAPH_GAP = 0.6

MAX_DOCX_ENTRIES = 10_000
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

#: The page separator this module writes between pages. Retrieval maps chunk
#: offsets back to these to turn a hit into a citation a reader can check
#: ("page 7 of the contract"). It is a positioning device, never content, so
#: anything shown to a user or sent to a model must strip it first — see
#: ``strip_page_markers``. Defined here, next to the only code that emits it,
#: because three modules had drifted their own copies of this pattern.
PAGE_MARKER = re.compile(r"^--- Page (\d+) ---$", re.MULTILINE)


def format_page_marker(number: int) -> str:
    """Render the separator that precedes page ``number``'s body."""
    return f"--- Page {number} ---"


def strip_page_markers(text: str) -> str:
    """Remove page separators from text shown to users or sent to a model."""
    return re.sub(r"\n{2,}", "\n\n", PAGE_MARKER.sub("", text)).strip()


def iter_pages(content: str) -> List[Tuple[Optional[int], str]]:
    """Split ``content`` by ``PAGE_MARKER`` into ``(page_number, body)`` pairs.

    Returns ``[(None, content)]`` when no page markers are present (or empty list
    when ``content`` is blank). Empty marker-only pages are skipped.
    """
    if not content or not content.strip():
        return []

    matches = list(PAGE_MARKER.finditer(content))
    if not matches:
        return [(None, content)]

    pages: List[Tuple[Optional[int], str]] = []
    preamble = content[: matches[0].start()].strip("\r\n")
    if preamble.strip():
        pages.append((None, preamble))

    for index, match in enumerate(matches):
        page_number = int(match.group(1))
        body_start = match.end()
        body_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(content)
        )
        body = content[body_start:body_end].strip("\r\n")
        if body.strip():
            pages.append((page_number, body))

    return pages


#: Extensions handled by a text extractor.
TEXT_EXTENSIONS = {".txt", ".md", ".csv"}
#: Image formats, read with OCR.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}


class TextExtractionError(Exception):
    """Raised when a document's text cannot be extracted.

    The message is written for the person who uploaded the file and is
    surfaced verbatim on the document record, so it must not quote a library's
    exception: those name server paths. Chain it with ``from`` for the log.
    ``metadata`` is stored on the document that was refused.
    """

    def __init__(self, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.metadata = metadata


async def extract_text_from_file(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text and metadata from a document.

    Args:
        file_path: Absolute path to the stored upload.

    Returns:
        ``(text, metadata)``. ``text`` is always real document content.

    Raises:
        TextExtractionError: if the format is unsupported, the file is
            corrupt, or it contains no extractable text.
    """
    file_extension = os.path.splitext(file_path)[1].lower()
    file_size = await asyncio.to_thread(os.path.getsize, file_path)

    metadata: Dict[str, Any] = {
        "filename": os.path.basename(file_path),
        "file_type": file_extension,
        "file_size": file_size,
        "extracted_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    if file_extension == ".pdf":
        text, extra = await _extract_from_pdf(file_path)
    elif file_extension in (".doc", ".docx"):
        text, extra = await _extract_from_docx(file_path)
    elif file_extension in TEXT_EXTENSIONS:
        text, extra = await _extract_from_text(file_path)
    elif file_extension in IMAGE_EXTENSIONS:
        text, extra = await _extract_from_image(file_path)
    else:
        raise TextExtractionError(
            f"'{file_extension}' is not a supported document format."
        )

    metadata.update(extra)

    if not text.strip():
        unavailable_reason = metadata.get("ocr_unavailable_reason")
        if unavailable_reason:
            raise TextExtractionError(
                "No text could be read from this scanned PDF because OCR is "
                f"unavailable: {unavailable_reason}",
                metadata=metadata,
            )
        raise TextExtractionError(
            "No text could be read from this document. It may be a scan "
            "without a text layer, password-protected, or empty."
        )

    return text, metadata


async def _extract_from_text(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Read a plain-text file, tolerating imperfect encodings."""
    # Latin-1 maps every byte, so the last attempt always succeeds; better a few
    # odd characters than rejecting a document over one bad byte. cp1252 goes
    # first because latin-1 turns its curly quotes into control characters.
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            async with aiofiles.open(file_path, encoding=encoding) as handle:
                text = await handle.read()
            break
        except UnicodeDecodeError:
            logger.info("%s is not valid %s", file_path, encoding)

    return text, {"pages": 1, "word_count": len(text.split())}


def _pdf_page_text(page: Any) -> str:
    """Return the text of a page with a blank line between its paragraphs.

    ``extract_text`` marks no paragraphs, and comparing documents and splitting
    them for search both rely on blank lines.
    """
    text = ""
    previous = None
    for line in page.extract_text_lines(return_chars=False):
        if previous is not None:
            height = min(
                line["bottom"] - line["top"], previous["bottom"] - previous["top"]
            )
            gap = line["top"] - previous["bottom"]
            text += "\n\n" if gap > PARAGRAPH_GAP * height else "\n"
        text += line["text"]
        previous = line
    return text


def _extract_pdf_sync(
    file_path: str,
) -> Tuple[Dict[int, str], int, List[int]]:
    """Synchronously extract raw page text using pdfplumber."""
    pages: Dict[int, str] = {}
    failed_pages: List[int] = []
    page_count = 0

    try:
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, start=1):
                try:
                    # Cleaned here so a page holding only markup counts as empty.
                    pages[page_number] = _normalise_whitespace(_pdf_page_text(page))
                except Exception as exc:
                    # One unreadable page should not lose the other 99.
                    logger.warning(
                        "Page %s of %s could not be read: %s",
                        page_number,
                        file_path,
                        exc,
                    )
                    failed_pages.append(page_number)
    except TextExtractionError:
        raise
    except Exception as exc:
        raise TextExtractionError(
            "This PDF could not be opened. It may be corrupt or password-protected."
        ) from exc

    return pages, page_count, failed_pages


async def _extract_from_pdf(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a PDF, page by page.

    Page markers are emitted so retrieval can map a chunk back to a page
    number and cite it.
    """
    if pdfplumber is None:
        raise TextExtractionError(
            "No PDF library is installed on the server. "
            "Install pdfplumber to enable PDF support."
        )

    pages, page_count, failed_pages = await asyncio.to_thread(
        _extract_pdf_sync, file_path
    )
    metadata: Dict[str, Any] = {"pages": page_count, "word_count": 0}

    #: Pages whose text is missing: a reader must not take the result as complete.
    unread = set(failed_pages)

    # A page whose text layer is empty or near-empty is a scan, so it goes to OCR.
    scanned = [
        number
        for number, body in sorted(pages.items())
        if len(body.strip()) < MIN_CHARS_FOR_TEXT_LAYER
    ]
    if scanned:
        available, reason = ocr_availability()
        if available:
            if len(scanned) > MAX_OCR_PAGES:
                logger.warning(
                    "Document has %s pages needing OCR; processing the first %s.",
                    len(scanned),
                    MAX_OCR_PAGES,
                )
            try:
                read = await ocr_pdf_pages(file_path, scanned[:MAX_OCR_PAGES])
            except Exception as exc:
                logger.warning("OCR failed for %s: %s", file_path, exc)
                read = {}
            unread.update(set(scanned) - set(read))
            recovered = {number: body for number, body in read.items() if body.strip()}
            pages.update(recovered)
            if recovered:
                # Surfaced on the document so a reader knows which pages were
                # machine-read rather than extracted, and can weigh them.
                metadata["ocr_pages"] = sorted(recovered)
                metadata["ocr_engine"] = reason
        else:
            metadata["ocr_unavailable_reason"] = reason
            unread.update(scanned)

    text = _normalise_whitespace(
        "\n".join(
            f"{format_page_marker(number)}\n{body}"
            for number, body in sorted(pages.items())
            if body.strip()
        )
    )
    metadata["word_count"] = len(text.split())
    if unread:
        metadata["ocr_skipped_pages"] = sorted(unread)

    return text, metadata


async def _extract_from_image(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Read text off an image with OCR.

    When OCR is unavailable the upload is still refused, with the reason it is
    unavailable rather than a blanket "not supported". Indexing a placeholder
    would make the document appear searchable while holding nothing.
    """
    available, reason = ocr_availability()
    if not available:
        raise TextExtractionError(
            f"This is an image, so it needs OCR to be read, and OCR is not "
            f"available: {reason}",
            metadata={"ocr_unavailable_reason": reason},
        )

    text = await ocr_image_file(file_path)
    if text is None:
        raise TextExtractionError(
            "OCR could not read this image. The file may be damaged, or the text "
            "took too long to read."
        )
    if not text.strip():
        raise TextExtractionError(
            "OCR ran on this image but found no readable text. It may be a "
            "photo without writing, or too low-resolution to read."
        )

    # Page 1 marker keeps citations uniform with PDFs, so an image cites as
    # "page 1" rather than as a special case everywhere downstream.
    return f"{format_page_marker(1)}\n{text}", {
        "pages": 1,
        "word_count": len(text.split()),
        "ocr_pages": [1],
        "ocr_engine": reason,
    }


def _validate_docx_archive(file_path: str) -> None:
    """Validate DOCX ZIP container limits before handing to python-docx."""
    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            entries = archive.infolist()
            if len(entries) > MAX_DOCX_ENTRIES:
                raise TextExtractionError(
                    f"Word document contains too many archive entries ({len(entries)})."
                )
            # The declared size is a real bound: zipfile never returns more than it,
            # and a header that understates the stream fails its CRC check.
            total_uncompressed = sum(info.file_size for info in entries)
            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise TextExtractionError(
                    "Word document exceeds the maximum uncompressed size limit."
                )
    except TextExtractionError:
        raise
    except zipfile.BadZipFile as exc:
        raise TextExtractionError(
            "This Word document could not be opened. Note that the "
            "legacy .doc format is not supported — save it as .docx."
        ) from exc
    except OSError as exc:
        raise TextExtractionError("This Word document could not be opened.") from exc


def _extract_docx_sync(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Synchronously validate and extract paragraphs and table cells from DOCX."""
    _validate_docx_archive(file_path)

    try:
        document = DocxDocument(file_path)
    except Exception as exc:
        raise TextExtractionError(
            "This Word document could not be opened. Note that the "
            "legacy .doc format is not supported — save it as .docx."
        ) from exc

    parts = [p.text for p in document.paragraphs if p.text.strip()]

    # Tables carry much of the content in contracts and invoices; taking only
    # paragraphs silently dropped it.
    table_count = 0
    for table in document.tables:
        table_count += 1
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    text = _normalise_whitespace("\n\n".join(parts))
    return text, {
        "pages": 1,
        "paragraphs": len(document.paragraphs),
        "tables": table_count,
        "word_count": len(text.split()),
    }


async def _extract_from_docx(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract paragraphs and table cells from a Word document."""
    if DocxDocument is None:
        raise TextExtractionError(
            "python-docx is not installed on the server, so Word documents "
            "cannot be read."
        )

    return await asyncio.to_thread(_extract_docx_sync, file_path)


#: pdfplumber emits (cid:NNN) for glyphs it cannot map to a character —
#: bullets and dingbats, mostly. Left in place they end up in citation
#: previews and in the context handed to the model.
_CID_ARTEFACT = re.compile(r"\(cid:\d+\)")

#: Inline formatting tags that reached the text layer as literal characters.
#:
#: PDF generators that take marked-up paragraphs — ReportLab and
#: wkhtmltopdf among them — write the tags into the page when a style is
#: missing or the markup is not recognised. The bundled invoice samples do
#: exactly this: `<b>TOTAL DUE: $8385.00</b>` is in the text layer of all ten,
#: so it flowed into summaries, search results and exports.
#:
#: Deliberately a closed list of inline formatting tags rather than a general
#: tag stripper. A document that is *about* markup keeps its content: only
#: these six are removed, and a `<div>`, a `<script>` or an XML element in a
#: technical document passes through untouched.
_INLINE_MARKUP = re.compile(r"</?(?:b|i|u|em|strong|br)\s*/?>", re.IGNORECASE)


def _normalise_whitespace(text: str) -> str:
    """Clean up extraction artefacts and collapse redundant whitespace."""
    text = _CID_ARTEFACT.sub("•", text)
    text = _INLINE_MARKUP.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
