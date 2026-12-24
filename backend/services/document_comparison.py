"""Comparing two documents.

"What changed between v1 and v2 of this contract" is the question this
answers. The result is derived entirely from the two documents' extracted
text — no model is involved, so there is nothing to hallucinate and nothing to
degrade when Ollama is absent. Every reported change quotes the text it came
from and the page it is on, which is the same standard the rest of the system
holds citations to.

Paragraphs are the unit of comparison rather than lines or words. A line diff
of reflowed text reports every line of a paragraph as changed when one word
moved; a word diff loses the context needed to see what a change means.
"""

from __future__ import annotations

import asyncio
import difflib
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from backend.common.helpers import PAGE_MARKER, iter_pages
from backend.utils.exceptions import AppError

#: Changes returned per comparison. A rewritten hundred-page contract would
#: otherwise produce a response nobody can read and a payload nobody wants.
MAX_CHANGES = 200

#: Paragraphs shorter than this are joined onto the previous one on the page.
#: Extraction leaves stray fragments — a page number, a heading rule — and
#: reporting each as an independent change buries the real edits. They are never
#: left out: a short paragraph can be the amount that changed.
MIN_PARAGRAPH_CHARS = 3

#: Text with more lines per paragraph than this marks no paragraphs, as in a CSV
#: file, and is compared line by line. Otherwise one edit would change it all.
MAX_LINES_PER_PARAGRAPH = 12

#: Seconds one comparison may take.
MAX_SECONDS = 10

#: Pairs of equal lines, one from each document, above which very frequent lines
#: start no match. The result can then name more changes than necessary, but
#: never misses one.
MAX_PAIRS = 1_000_000

# Not the default pool: search and the database use that one.
_threads = ThreadPoolExecutor(2, thread_name_prefix="compare")
#: Users with a comparison that is running.
_comparing: Set[str] = set()

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_WHITESPACE = re.compile(r"\s+")


@dataclass
class Paragraph:
    """One unit of comparison, with the page it appears on."""

    text: str
    page: Optional[int]


@dataclass
class Change:
    """One difference between the two documents."""

    kind: Literal["added", "removed", "changed"]
    left: List[str] = field(default_factory=list)
    right: List[str] = field(default_factory=list)
    left_page: Optional[int] = None
    right_page: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "left": self.left,
            "right": self.right,
            "left_page": self.left_page,
            "right_page": self.right_page,
        }


def _normalise(text: str) -> str:
    """Collapse whitespace so reflowed text is not reported as a change."""
    return _WHITESPACE.sub(" ", text).strip()


def _marks_paragraphs(content: str) -> bool:
    blocks = [block for block in _PARAGRAPH_SPLIT.split(content) if block.strip()]
    lines = sum(len(block.strip().splitlines()) for block in blocks)
    return lines <= MAX_LINES_PER_PARAGRAPH * len(blocks)


def split_paragraphs(content: str, by_line: bool = False) -> List[Paragraph]:
    """Split extracted text into paragraphs, each tagged with its page.

    ``content`` is the stored text, still carrying its ``--- Page N ---``
    markers; those drive the page numbers and are not themselves compared.
    """
    #: The page and the pieces of each paragraph.
    paragraphs: List[Tuple[Optional[int], List[str]]] = []

    for page_number, page_text in iter_pages(content):
        blocks = page_text.splitlines() if by_line else _PARAGRAPH_SPLIT.split(page_text)
        for block in blocks:
            body = _normalise(PAGE_MARKER.sub("", block))
            if not body:
                continue
            previous = paragraphs[-1] if paragraphs else None
            if (
                len(body) < MIN_PARAGRAPH_CHARS
                and previous is not None
                and previous[0] == page_number
            ):
                previous[1].append(body)
            else:
                paragraphs.append((page_number, [body]))

    return [Paragraph(text=" ".join(parts), page=page) for page, parts in paragraphs]


class ComparisonTooLong(AppError):
    """These two documents would keep a thread busy for too long."""

    def __init__(self) -> None:
        super().__init__(
            "These documents take too long to compare. They are too long, or repeat "
            "the same lines too often.",
            status_code=422,
        )


class _LimitedMatcher(difflib.SequenceMatcher):
    """A matcher that gives up at ``deadline``.

    One search for the longest match looks at every pair of equal lines, and
    there can be as many searches as lines.
    """

    def __init__(self, a: List[str], b: List[str], deadline: float) -> None:
        self._deadline = deadline
        repeats = Counter(b)
        pairs = sum(repeats[line] for line in a)
        super().__init__(a=a, b=b, autojunk=pairs > MAX_PAIRS)
        if self.autojunk:
            # Without the frequent lines, which difflib has just left out.
            pairs = sum(len(self.b2j.get(line, ())) for line in a)
        # More take longer than MAX_SECONDS, and difflib cannot be stopped at first.
        if pairs > 15 * MAX_PAIRS:
            raise ComparisonTooLong()

    def find_longest_match(self, *args: Any, **kwargs: Any) -> difflib.Match:
        if time.monotonic() > self._deadline:
            raise ComparisonTooLong()
        return super().find_longest_match(*args, **kwargs)


def _shared_start(a: List[str], b: List[str]) -> int:
    """How many lines both lists start with."""
    return sum(
        1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a, b, strict=False))
    )


def compare_documents(left_content: str, right_content: str) -> Dict[str, Any]:
    """Return the paragraph-level differences between two documents.

    ``left`` is the older or baseline document; ``right`` is what it is being
    compared against.

    Raises:
        ComparisonTooLong: when it would take longer than ``MAX_SECONDS``.
    """
    deadline = time.monotonic() + MAX_SECONDS
    # Both the same way, or equal text would look different.
    by_line = not (_marks_paragraphs(left_content) and _marks_paragraphs(right_content))
    left = split_paragraphs(left_content, by_line)
    right = split_paragraphs(right_content, by_line)

    # What both start and end with needs no search. In a long table that is
    # usually nearly all of it.
    a, b = [p.text for p in left], [p.text for p in right]
    start = _shared_start(a, b)
    end = _shared_start(a[start:][::-1], b[start:][::-1])
    matcher = _LimitedMatcher(a[start : len(a) - end], b[start : len(b) - end], deadline)

    changes: List[Change] = []
    unchanged = start + end

    for tag, *positions in matcher.get_opcodes():
        i1, i2, j1, j2 = (start + position for position in positions)
        if tag == "equal":
            unchanged += i2 - i1
            continue

        kind = {"replace": "changed", "delete": "removed", "insert": "added"}[tag]
        changes.append(
            Change(
                kind=kind,
                left=[p.text for p in left[i1:i2]],
                right=[p.text for p in right[j1:j2]],
                left_page=left[i1].page if i1 < i2 else None,
                right_page=right[j1].page if j1 < j2 else None,
            )
        )

    added_count = sum(1 for c in changes if c.kind == "added")
    removed_count = sum(1 for c in changes if c.kind == "removed")
    changed_count = sum(1 for c in changes if c.kind == "changed")

    truncated = len(changes) > MAX_CHANGES
    if truncated:
        changes = changes[:MAX_CHANGES]

    total = len(left) + len(right)
    return {
        "changes": [change.to_dict() for change in changes],
        "added": added_count,
        "removed": removed_count,
        "changed": changed_count,
        "unchanged_paragraphs": unchanged,
        "left_paragraphs": len(left),
        "right_paragraphs": len(right),
        # 1.0 means the two texts are paragraph-for-paragraph identical.
        "similarity": round((2 * unchanged / total) if total else 1.0, 4),
        "truncated": truncated,
    }


class ComparisonRunning(AppError):
    """This user has to wait for the comparison before."""

    def __init__(self) -> None:
        super().__init__(
            "Your last comparison is still running. Try again in a few seconds.",
            status_code=429,
        )


async def compare_for(
    owner_id: str, left_content: str, right_content: str
) -> Dict[str, Any]:
    """Compare in a thread, one at a time for each user.

    Raises:
        ComparisonRunning: when this user has one running already. Waiting ones would
            keep their texts in memory and the server from stopping.
        ComparisonTooLong: see ``compare_documents``.
    """
    if owner_id in _comparing:
        raise ComparisonRunning()
    _comparing.add(owner_id)
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _threads, compare_documents, left_content, right_content
        )
    finally:
        _comparing.discard(owner_id)
