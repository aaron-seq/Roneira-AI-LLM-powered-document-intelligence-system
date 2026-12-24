"""Rendering a processed document as something portable.

The point of exporting is to take the work out of the tool: a summary, the
extracted details and the provenance, in a file that can be pasted into a
ticket or attached to an email. Markdown because it reads as plain text when
nothing renders it, and because every wiki and issue tracker accepts it.

Possible personal data is listed as counts so a reader knows the document was
flagged. That is not redaction: the export also carries the document's own text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

#: What starts formatting, a link, a picture or HTML inside a line. An underscore
#: inside a word, as in a filename, starts nothing.
_ACTIVE = re.compile(r"([\\`*\[<]|~(?=~)|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9]))")
#: What starts a heading, list, quote or rule at the start of a line.
_BLOCK_START = re.compile(
    r"(?m)^([ \t]*)(>|#+(?=\s|$)|[-+](?=\s|$|-)|=+(?=[ \t]*$))|^([ \t]*\d+)([.)])(?=\s|$)"
)


def _plain(text: Any) -> str:
    """Text from a document, so that a Markdown viewer shows it and nothing more.

    A picture in it could otherwise be loaded from its author's server as soon
    as someone opens the export.
    """
    escaped = _ACTIVE.sub(r"\\\1", str(text))
    return _BLOCK_START.sub(lambda m: f"{m[1] or m[3] or ''}\\{m[2] or m[4]}", escaped)


def _fenced(text: str) -> List[str]:
    """Text in a code block that nothing in it can close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence, text, fence]


def _lines_for_entities(entities: Dict[str, List[str]]) -> List[str]:
    if not entities:
        return []
    lines = ["## Extracted details", ""]
    for entity_type, values in sorted(entities.items()):
        lines.append(f"- **{entity_type.title()}**: {', '.join(map(_plain, values))}")
    lines.append("")
    return lines


def _lines_for_pii(pii: Dict[str, Any]) -> List[str]:
    if not pii.get("found") and not pii.get("truncated"):
        return []
    counts = ", ".join(
        f"{count} x {kind.lower().replace('_', ' ')}"
        for kind, count in sorted(pii.get("by_type", {}).items())
    )
    partial = (
        ["> Only the first part of this long document was checked.", ">"]
        if pii.get("truncated")
        else []
    )
    return [
        "## Possible personal data",
        "",
        f"{counts or 'None found'}.",
        "",
        *partial,
        "> Found by pattern matching, so treat this as a prompt to check rather",
        "> than a verdict. Nothing is redacted: this file includes the",
        "> document's own text.",
        "",
    ]


def render_markdown(document: Dict[str, Any]) -> str:
    """Render a document's analysis as Markdown.

    ``document`` is the payload of ``GET /api/documents/{id}``.
    """
    insights = document.get("ai_insights") or {}
    result = document.get("result") or {}
    metadata = result.get("metadata") or {}

    title = document.get("filename") or document.get("document_id") or "Document"
    lines: List[str] = [f"# {_plain(title)}", ""]

    facts = []
    if document.get("page_count"):
        facts.append(f"{document['page_count']} pages")
    if document.get("word_count"):
        facts.append(f"{document['word_count']} words")
    if document.get("checksum"):
        facts.append(f"SHA-256 `{document['checksum'][:16]}…`")
    if facts:
        lines += [" · ".join(facts), ""]

    # Provenance a reader needs in order to weigh the rest of the file.
    caveats = []
    if metadata.get("ocr_pages"):
        pages = ", ".join(str(p) for p in metadata["ocr_pages"])
        caveats.append(
            f"Page(s) {pages} had no text layer and were read with OCR, so that "
            f"text is only as good as the scan."
        )
    if document.get("ocr_skipped_pages"):
        pages = ", ".join(str(p) for p in document["ocr_skipped_pages"])
        caveats.append(f"Page(s) {pages} could not be read, so nothing here covers them.")
    if document.get("unreadable_characters"):
        caveats.append(
            f"{document['unreadable_characters']} character(s) could not be read. "
            "\ufffd stands in their place."
        )
    if document.get("embeddings_are_real") is False:
        caveats.append(
            "Indexed without an embedding model, so it is matched on keywords "
            "rather than meaning."
        )
    if caveats:
        lines += ["> " + c for c in caveats] + [""]

    if insights.get("summary"):
        source = insights.get("summary_source")
        # A verbatim "summary" is the whole document, so heading it "Summary"
        # would misdescribe it.
        lines += ["## Document text" if source == "verbatim" else "## Summary", ""]
        if source == "extractive":
            lines += [
                "_Sentences selected from the document itself; no model was involved._",
                "",
            ]
        elif source == "verbatim":
            lines += [
                "_Short enough to read in full, so nothing was summarised._",
                "",
            ]
        lines += [_plain(insights["summary"]), ""]

    lines += _lines_for_entities(insights.get("entities") or {})
    lines += _lines_for_pii(insights.get("pii") or {})

    text = result.get("original_text") or ""
    if text.strip():
        lines += ["## Extracted text", "", *_fenced(text.strip()), ""]

    return "\n".join(lines).rstrip() + "\n"


def _page_label(left: Optional[int], right: Optional[int]) -> str:
    """Name the page on each side, worded like formatComparisonPageLabel in the UI."""
    if left and left == right:
        return f" — page {left}"
    sides = [
        f"{side} p. {page}" for side, page in (("left", left), ("right", right)) if page
    ]
    return f" — {', '.join(sides)}" if sides else ""


def render_comparison_markdown(comparison: Dict[str, Any]) -> str:
    """Render a document comparison as Markdown."""
    left = _plain(comparison.get("left_filename") or comparison["left_document_id"])
    right = _plain(comparison.get("right_filename") or comparison["right_document_id"])

    similarity = round((comparison.get("similarity") or 0) * 100)
    lines = [
        f"# {left} → {right}",
        "",
        f"{similarity}% unchanged · {comparison.get('changed', 0)} changed · "
        f"{comparison.get('added', 0)} added · {comparison.get('removed', 0)} removed",
        "",
        "_Computed from the text of both documents; nothing here is generated._",
        "",
    ]
    for side, name in (("left", left), ("right", right)):
        if comparison.get(f"{side}_unread_pages"):
            pages = ", ".join(str(p) for p in comparison[f"{side}_unread_pages"])
            lines += [
                f"> Could not be read and so not compared: page(s) {pages} of {name}.",
                "",
            ]
        if comparison.get(f"{side}_unreadable_characters"):
            lines += [
                f"> {comparison[f'{side}_unreadable_characters']} character(s) of "
                f"{name} could not be read. \ufffd stands in their place.",
                "",
            ]

    for change in comparison.get("changes", []):
        pages = _page_label(change.get("left_page"), change.get("right_page"))
        lines += [f"## {change['kind'].title()}{pages}", ""]
        for paragraph in change.get("left", []):
            lines.append(f"- ~~{_plain(paragraph)}~~")
        for paragraph in change.get("right", []):
            lines.append(f"- {_plain(paragraph)}")
        lines.append("")

    if comparison.get("truncated"):
        lines += ["_Only the first changes are shown._", ""]

    return "\n".join(lines).rstrip() + "\n"
