"""OCR for scanned pages and image uploads.

Scope is deliberately narrow: rasterise a page, read the text off it, report
honestly when that is not possible. Everything else — preprocessing pipelines,
multiple competing engines, confidence voting — is absent until there is
evidence it improves an answer.

Dependencies are the ones already in the tree. ``pypdfium2`` arrives with
pdfplumber and renders a page without an external toolchain; ``Pillow`` is
already a requirement. Only ``pytesseract`` is new, and it is a thin wrapper:
the actual OCR is done by the **tesseract binary**, which is a system package
and not installable with pip. When that binary is missing, OCR reports itself
unavailable and the caller degrades visibly — the same contract the embedding
and LLM services follow.

This lives in ``common`` rather than ``services`` on purpose: it is a detail of
text extraction, which ``common/helpers.py`` needs. Importing it from
``backend.services`` would load that package's ``__init__``, which imports
``document_processor``, which imports ``helpers`` — a cycle.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from functools import lru_cache
from typing import Any, Collection, Dict, List, Tuple

from backend.core.config import get_settings

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None

try:
    import pypdfium2
except ImportError:  # pragma: no cover - optional dependency
    pypdfium2 = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None

logger = logging.getLogger(__name__)

#: Largest image accepted for OCR. An A3 page at 600 DPI is 70 million pixels.
MAX_IMAGE_PIXELS = 90_000_000
if Image is not None:
    # Pillow only warns at its limit; it refuses the image above twice that.
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS // 2

#: A page with fewer than this many non-whitespace characters is treated as
#: having no usable text layer, and is a candidate for OCR. Scanned pages
#: routinely yield a handful of stray characters rather than a clean zero.
MIN_CHARS_FOR_TEXT_LAYER = 24

#: Rendering scale. Tesseract wants roughly 300 DPI; PDF user space is 72 DPI.
_RENDER_SCALE = 300 / 72

_TIFF_SUBFILE_TYPE = 254

#: A page too large to render at 100 DPI is reported as unread: at less than
#: that, normal print is too small to read.
_MIN_RENDER_SCALE = 100 / 72

#: Longest time tesseract may take for one page or image.
OCR_TIMEOUT_SECONDS = 120

#: Cap on pages rasterised for one document. Rendering and OCR are the most
#: expensive things this service does, and an unbounded loop over a 900-page
#: scan would occupy a worker indefinitely.
MAX_OCR_PAGES = 50

#: When to start no more pages, on the ``time.monotonic`` clock. The process that
#: reads a file sets it, so that a slow scan ends with a list of unread pages.
deadline = math.inf


@lru_cache(maxsize=8)
def _probe_tesseract(configured: str) -> Tuple[bool, str]:
    """Probe the tesseract binary for ``configured`` path (or PATH when empty)."""
    if configured:
        if not os.path.isfile(configured):
            logger.warning("TESSERACT_PATH points at nothing: %s", configured)
            return False, "TESSERACT_PATH does not point at a file on the server."
        pytesseract.pytesseract.tesseract_cmd = configured

    try:
        version = pytesseract.get_tesseract_version()
    except Exception:
        # Covers TesseractNotFoundError and anything the wrapper raises when
        # the binary is present but unusable.
        return False, (
            "The tesseract binary was not found. It is a system package, not a "
            "pip install — see the OCR section of the README."
        )

    return True, f"tesseract {version}"


def ocr_availability() -> Tuple[bool, str]:
    """Return ``(available, reason)`` for OCR.

    Checks live settings and Python dependencies before probing the tesseract
    binary (cached per ``tesseract_path``). The reason is written for users.
    """
    settings = get_settings()

    if not settings.enable_ocr:
        return False, "OCR is disabled (ENABLE_OCR=false)."
    if pytesseract is None:
        return False, "pytesseract is not installed on the server."
    if Image is None:
        return False, "Pillow is not installed on the server."
    if pypdfium2 is None:
        return False, "pypdfium2 is not installed on the server."

    configured = (settings.tesseract_path or "").strip()
    return _probe_tesseract(configured)


def ocr_is_available() -> bool:
    return ocr_availability()[0]


def _image_to_text(image) -> str:
    """Run tesseract over one PIL image."""
    seconds = min(OCR_TIMEOUT_SECONDS, deadline - time.monotonic())
    if seconds <= 0:
        raise TimeoutError("no time is left for this document")
    return pytesseract.image_to_string(image, timeout=seconds) or ""


def _render_scale(width: float, height: float) -> float:
    """Return the best scale that keeps a page within ``MAX_IMAGE_PIXELS``."""
    pixels = max(width * _RENDER_SCALE, 1) * max(height * _RENDER_SCALE, 1)
    scale = _RENDER_SCALE * min(1.0, math.sqrt(MAX_IMAGE_PIXELS / pixels))
    if scale < _MIN_RENDER_SCALE:
        raise ValueError(f"the page is too large ({width:.0f} x {height:.0f} points)")
    return scale


def _is_preview(image: Any) -> bool:
    """True for a smaller copy of another page, which TIFF files may hold."""
    return bool(getattr(image, "tag_v2", {}).get(_TIFF_SUBFILE_TYPE, 0) & 1)


def _ocr_image_sync(file_path: str) -> Tuple[Dict[int, str], int]:
    """Read every page of a TIFF, and the one picture of any other image."""
    results: Dict[int, str] = {}
    page_count = 0
    with Image.open(file_path) as image:
        frames = getattr(image, "n_frames", 1) if image.format == "TIFF" else 1
        for frame in range(frames):
            page_number = page_count + 1
            try:
                image.seek(frame)
                if _is_preview(image):
                    continue
                page_count = page_number
                # Without time the pages are still counted, but not decoded.
                if page_number > MAX_OCR_PAGES or time.monotonic() >= deadline:
                    continue
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"it is too large ({image.width} x {image.height})")
                # Tesseract is markedly better on greyscale than on a colour scan.
                results[page_number] = _image_to_text(image.convert("L"))
            except Exception as exc:
                # One bad page must not lose the rest of the document.
                page_count = page_number
                logger.warning("OCR failed on page %s: %s", page_number, exc)
    return results, page_count


def _hide_text(page: Any) -> None:
    """Leave the pictures of a page."""
    raw = pypdfium2.raw
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
        raw.FPDFTextObj_SetTextRenderMode(item, raw.FPDF_TEXTRENDERMODE_INVISIBLE)


def _ocr_pdf_pages_sync(
    file_path: str, page_numbers: List[int], pictures_only: Collection[int] = ()
) -> Dict[int, str]:
    """Rasterise the given 1-based pages and OCR each one."""
    results: Dict[int, str] = {}
    pdf = pypdfium2.PdfDocument(file_path)
    try:
        total_pages = len(pdf)
        for page_number in page_numbers:
            if time.monotonic() >= deadline:
                logger.warning("No time is left for page %s and later", page_number)
                break
            if page_number < 1 or page_number > total_pages:
                logger.warning(
                    "Skipping out-of-range PDF page %s (total pages: %s)",
                    page_number,
                    total_pages,
                )
                continue
            page = pdf[page_number - 1]
            try:
                if page_number in pictures_only:
                    _hide_text(page)
                bitmap = page.render(
                    scale=_render_scale(*page.get_size()), grayscale=True
                )
                image = bitmap.to_pil()
                try:
                    text = _image_to_text(image)
                finally:
                    image.close()
                results[page_number] = text
            except Exception as exc:
                # One bad page must not lose the rest of the document.
                logger.warning("OCR failed on page %s: %s", page_number, exc)
            finally:
                page.close()
    finally:
        pdf.close()
    return results


async def ocr_pdf_pages(
    file_path: str, page_numbers: List[int], pictures_only: Collection[int] = ()
) -> Dict[int, str]:
    """OCR selected pages of a PDF, of some of them only the pictures.

    Returns ``{page_number: text}`` for the pages that were read. A blank page
    has empty text; a page that failed is absent.
    """
    if not page_numbers or not ocr_is_available() or pypdfium2 is None:
        return {}

    # tesseract and page rendering are blocking and CPU-bound; keep them off
    # the event loop so the API stays responsive during a large upload.
    return await asyncio.to_thread(
        _ocr_pdf_pages_sync, file_path, page_numbers, pictures_only
    )


async def ocr_image_file(file_path: str) -> Tuple[Dict[int, str], int]:
    """OCR a standalone image upload.

    Returns ``({page_number: text}, number of pages)``. A page that failed or is past
    the limit is absent, and so is every page when OCR is unavailable.
    """
    if not ocr_is_available():
        return {}, 0

    try:
        return await asyncio.to_thread(_ocr_image_sync, file_path)
    except Image.DecompressionBombError as exc:
        # Imported here because helpers imports this module.
        from backend.common.helpers import TextExtractionError

        raise TextExtractionError(
            "This image is too large to read. The limit is "
            f"{MAX_IMAGE_PIXELS // 1_000_000} megapixels."
        ) from exc
    except Exception as exc:
        logger.warning("OCR failed for image %s: %s", file_path, exc)
        return {}, 0
