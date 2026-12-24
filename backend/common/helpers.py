"""Text extraction from uploaded documents.

Extraction failures raise ``TextExtractionError``. An error returned as text
would be indexed, found by a search and cited in an answer.
"""

from __future__ import annotations

import asyncio
import codecs
import logging
import os
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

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
    from docx.oxml import parse_xml
    from lxml import etree
except ImportError:  # pragma: no cover - optional dependency
    DocxDocument = None

logger = logging.getLogger(__name__)

#: A gap between two lines of a PDF above this share of their height separates
#: paragraphs. Single-spaced lines are about 0.2 apart.
PARAGRAPH_GAP = 0.6

MAX_DOCX_ENTRIES = 10_000
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

#: Longest text of one document, about 1,500 pages. A longer one is refused, not
#: cut: a document that ends early would look complete.
MAX_TEXT_CHARS = 5_000_000
TOO_MUCH_TEXT = (
    f"This document has more than {MAX_TEXT_CHARS:,} characters of text. "
    "Split it into smaller files."
)

#: Said when a file goes past the limits for reading it.
TOO_COMPLEX = (
    "This file is too large or too complex to read. Splitting it into smaller "
    "files may help."
)

#: A page that is mostly one picture is read with OCR as well, unless it has more
#: text than this: stamps and headers are short, the text of a searchable scan is
#: not.
MAX_STAMP_CHARS = 500

#: The page separator this module writes between pages. Retrieval maps chunk
#: offsets back to these to turn a hit into a citation a reader can check
#: ("page 7 of the contract"). It is a positioning device, never content, so
#: anything shown to a user or sent to a model must strip it first — see
#: ``strip_page_markers``. Defined here, next to the only code that emits it,
#: because three modules had drifted their own copies of this pattern.
PAGE_MARKER = re.compile(r"^--- Page (\d{1,6}) ---$", re.MULTILINE)


def format_page_marker(number: int) -> str:
    """Render the separator that precedes page ``number``'s body."""
    return f"--- Page {number} ---"


def _own_text(text: str) -> str:
    """Return text from a file so that it can be stored and split into pages.

    A line that looks like a page marker would set the page of what follows. It
    gets a no-break space, so it reads the same and is not one. PostgreSQL does not
    store NUL characters.
    """
    if len(text) > MAX_TEXT_CHARS:
        raise TextExtractionError(TOO_MUCH_TEXT)
    return PAGE_MARKER.sub(
        lambda marker: marker[0].replace(" ", "\u00a0", 1), text.replace("\x00", "")
    )


def strip_page_markers(text: str) -> str:
    """Remove page separators from text shown to users or sent to a model."""
    return re.sub(r"\n{2,}", "\n\n", PAGE_MARKER.sub("", text)).strip()


def _join_pages(pages: Dict[int, str]) -> str:
    """Put the marker of its page before each text."""
    return "\n".join(
        f"{format_page_marker(number)}\n{body}"
        for number, body in sorted(pages.items())
        if body.strip()
    )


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
    if len(text) > MAX_TEXT_CHARS:
        raise TextExtractionError(TOO_MUCH_TEXT)
    unreadable = text.count("\ufffd")
    if unreadable:
        metadata["unreadable_characters"] = unreadable

    if not text.strip():
        unavailable_reason = metadata.get("ocr_unavailable_reason")
        if unavailable_reason:
            raise TextExtractionError(
                "No text could be read from this scanned PDF because OCR is "
                f"unavailable: {unavailable_reason}",
                metadata=metadata,
            )
        skipped = metadata.get("ocr_skipped_pages")
        if skipped:
            raise TextExtractionError(
                f"OCR found no text in this document, and could not read {len(skipped)} "
                "of its pages. They may be damaged, may take too long to read, or "
                f"come after the first {MAX_OCR_PAGES}.",
                metadata=metadata,
            )
        raise TextExtractionError(
            "No text could be read from this document. It may be a scan "
            "without a text layer, password-protected, or empty."
        )

    return text, metadata


#: UTF-32 comes first: its mark starts with the one of UTF-16.
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def _decode(data: bytes) -> str:
    """Decode a text file. What cannot be read becomes U+FFFD."""
    for mark, encoding in _BYTE_ORDER_MARKS:
        if data.startswith(mark):
            return data.decode(encoding, "replace")

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", "replace")
    lost = text.count("\ufffd")
    # A few bad bytes among many accented letters: still UTF-8.
    if 2 * lost <= len(text) - len(text.encode("ascii", "ignore")):
        return text

    # Not Latin-1, which has control characters where this has curly quotes.
    return data.decode("cp1252", "replace")


def _read_text_file_sync(file_path: str) -> str:
    # No encoding takes more than four bytes for a character.
    if os.path.getsize(file_path) > 4 * MAX_TEXT_CHARS:
        raise TextExtractionError(TOO_MUCH_TEXT)
    with open(file_path, "rb") as handle:
        text = _decode(handle.read())
    return _own_text(text.replace("\r\n", "\n").replace("\r", "\n"))


async def _extract_from_text(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Read a plain-text file, tolerating imperfect encodings."""
    text = await asyncio.to_thread(_read_text_file_sync, file_path)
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


def _picture_shares(page: Any) -> Dict[Any, float]:
    """Return the share of the page that each of its pictures covers."""
    left, top, right, bottom = page.bbox
    area = max((right - left) * (bottom - top), 1)
    shares: Dict[Any, float] = {}
    for picture in page.images:
        width = min(picture["x1"], right) - max(picture["x0"], left)
        height = min(picture["bottom"], bottom) - max(picture["top"], top)
        # An inline picture has no number and belongs to this page alone.
        key = picture["stream"].objid or (page.page_number, len(shares))
        shares[key] = max(width, 0) * max(height, 0) / area
    return shares


def _extract_pdf_sync(
    file_path: str,
) -> Tuple[Dict[int, str], int, List[int], Set[int]]:
    """Read the text layer of each page.

    Returns the texts, the number of pages, the pages that could not be read, and
    those that are mostly a picture with little text on it.
    """
    pages: Dict[int, str] = {}
    failed_pages: List[int] = []
    pictures: Dict[int, Dict[Any, float]] = {}
    out_of_memory = False
    page_count = 0

    try:
        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, start=1):
                try:
                    # Cleaned here so a page holding only markup counts as empty.
                    body = _own_text(_normalise_whitespace(_pdf_page_text(page)))
                    if len(body) <= MAX_STAMP_CHARS:
                        pictures[page_number] = _picture_shares(page)
                    pages[page_number] = body
                except TextExtractionError:
                    raise
                except Exception as exc:
                    # One unreadable page should not lose the other 99.
                    logger.warning(
                        "Page %s of %s could not be read: %r",
                        page_number,
                        file_path,
                        exc,
                    )
                    failed_pages.append(page_number)
                    out_of_memory = out_of_memory or isinstance(exc, MemoryError)
                finally:
                    # pdfplumber keeps every character of a page until then.
                    page.close()
    except TextExtractionError:
        raise
    except MemoryError as exc:
        raise TextExtractionError(TOO_COMPLEX) from exc
    except Exception as exc:
        raise TextExtractionError(
            "This PDF could not be opened. It may be corrupt or password-protected."
        ) from exc

    if out_of_memory and not any(pages.values()):
        raise TextExtractionError(TOO_COMPLEX)

    # The background of a slide is on many pages, a scanned page is on one.
    used = Counter(key for shares in pictures.values() for key in shares)
    mostly_picture = {
        number
        for number, shares in pictures.items()
        if sum(share for key, share in shares.items() if used[key] == 1) > 0.5
    }
    return pages, page_count, failed_pages, mostly_picture


def _words(text: str) -> Set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _add_picture_text(layer: str, picture_text: str) -> str:
    """Return a page's own text and that of its picture, each once.

    The text layer of a searchable scan already holds what its picture shows.
    """
    read = _words(picture_text)
    if 2 * len(read & _words(layer)) >= len(read):
        return layer
    return f"{layer}\n\n{picture_text}"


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

    pages, page_count, failed_pages, mostly_picture = await asyncio.to_thread(
        _extract_pdf_sync, file_path
    )
    metadata: Dict[str, Any] = {"pages": page_count, "word_count": 0}

    #: Pages whose text is missing: a reader must not take the result as complete.
    unread = set(failed_pages)

    # A page whose text layer is empty or near-empty is a scan, so it goes to OCR.
    # So does a picture with a stamp on it, but its text layer is kept.
    empty = {
        number
        for number, body in pages.items()
        if len(body.strip()) < MIN_CHARS_FOR_TEXT_LAYER
    }
    stamped = mostly_picture - empty
    scanned = sorted(empty | stamped)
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
                read = await ocr_pdf_pages(file_path, scanned[:MAX_OCR_PAGES], stamped)
            except Exception as exc:
                logger.warning("OCR failed for %s: %s", file_path, exc)
                read = {}
            unread.update(set(scanned) - set(read))
            recovered = {}
            for number, body in read.items():
                body = _own_text(_normalise_whitespace(body))
                if number in stamped:
                    body = _add_picture_text(pages[number], body)
                if body and body != pages[number]:
                    recovered[number] = body
            pages.update(recovered)
            if recovered:
                # Surfaced on the document so a reader knows which pages were
                # machine-read rather than extracted, and can weigh them.
                metadata["ocr_pages"] = sorted(recovered)
                metadata["ocr_engine"] = reason
        else:
            metadata["ocr_unavailable_reason"] = reason
            unread.update(scanned)

    text = _join_pages(pages)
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

    pages, page_count = await ocr_image_file(file_path)
    if not pages:
        raise TextExtractionError(
            "OCR could not read this image. The file may be damaged, or the text "
            "took too long to read."
        )
    pages = {number: _own_text(body) for number, body in pages.items()}
    unread = sorted(set(range(1, page_count + 1)) - set(pages))
    if not unread and not any(body.strip() for body in pages.values()):
        raise TextExtractionError(
            "OCR ran on this image but found no readable text. It may be a "
            "photo without writing, or too low-resolution to read."
        )

    # Page markers keep citations uniform with PDFs, so an image cites as
    # "page 1" rather than as a special case everywhere downstream.
    metadata: Dict[str, Any] = {
        "pages": page_count,
        "word_count": sum(len(body.split()) for body in pages.values()),
        "ocr_pages": sorted(number for number, body in pages.items() if body.strip()),
        "ocr_engine": reason,
    }
    if unread:
        metadata["ocr_skipped_pages"] = unread
    return _join_pages(pages), metadata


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


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_WORD_CHARACTERS = {
    f"{_W}tab": "\t",
    f"{_W}ptab": "\t",
    f"{_W}cr": "\n",
    f"{_W}noBreakHyphen": "-",
}
#: Formatting, deleted text, and the copy of a text box for old versions of Word.
_WORD_SKIPPED = {f"{_W}{name}" for name in ("pPr", "rPr", "sdtPr", "del", "moveFrom")} | {
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
}


def _read_word_xml(element: Any, blocks: List[str], tables: List[Any]) -> str:
    """Append the paragraphs and table rows under ``element`` to ``blocks``.

    Returns the text that is in none of them. Each element is read once, whatever
    holds it: a content control, a text box, a merged cell or a table in a cell.
    """
    inline = []
    for child in element.iterchildren("*"):
        tag = child.tag
        if tag in _WORD_SKIPPED:
            continue
        if tag == f"{_W}t":
            inline.append(child.text or "")
        elif tag in _WORD_CHARACTERS:
            inline.append(_WORD_CHARACTERS[tag])
        elif tag == f"{_W}br":
            if child.get(f"{_W}type", "textWrapping") == "textWrapping":
                inline.append("\n")
        elif tag in (f"{_W}p", f"{_W}tc", f"{_W}tr"):
            parts: List[str] = []
            own = _read_word_xml(child, parts, tables)
            if tag == f"{_W}p":
                # Its text boxes come after it.
                blocks.extend([own, *parts])
            else:
                separator = " | " if tag == f"{_W}tr" else "\n"
                filled = [part.strip() for part in [*parts, own] if part.strip()]
                blocks.append(separator.join(filled))
        else:
            if tag == f"{_W}tbl":
                tables.append(child)
            inline.append(_read_word_xml(child, blocks, tables))
    return "".join(inline)


def _extract_docx_sync(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Read a Word document: its body in order, then headers, footers and notes."""
    _validate_docx_archive(file_path)

    blocks: List[str] = []
    margins: List[str] = []
    notes: List[str] = []
    tables: List[Any] = []
    try:
        document = DocxDocument(file_path)
        _read_word_xml(document.element.body, blocks, tables)
        for relation in document.part.rels.values():
            kind = relation.reltype.rsplit("/", 1)[-1]
            if kind in ("header", "footer"):
                _read_word_xml(parse_xml(relation.target_part.blob), margins, tables)
            elif kind in ("footnotes", "endnotes"):
                _read_word_xml(parse_xml(relation.target_part.blob), notes, tables)
    except Exception as exc:
        # What the parser reports when memory runs out, and when elements are
        # nested deeper than it allows.
        if isinstance(exc, MemoryError) or getattr(exc, "code", None) in (
            etree.ErrorTypes.ERR_NO_MEMORY,
            etree.ErrorTypes.ERR_RESOURCE_LIMIT,
        ):
            raise TextExtractionError(TOO_COMPLEX) from exc
        raise TextExtractionError(
            "This Word document could not be opened. Note that the "
            "legacy .doc format is not supported — save it as .docx."
        ) from exc

    # Each section has its own header, mostly with the same text.
    blocks += [*dict.fromkeys(margins), *notes]
    text = _own_text(
        _normalise_whitespace("\n\n".join(block for block in blocks if block.strip()))
    )
    return text, {
        "pages": 1,
        "paragraphs": len(document.paragraphs),
        "tables": len(tables),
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
