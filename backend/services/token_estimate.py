"""How many tokens a text takes, without the model's own tokenizer.

Ollama has no endpoint that counts them. The estimate is meant to be too high
rather than too low, so that what fits here also fits in the model. Compared
with the count of llama3.2:3b it was 1.0 to 1.9 times as high for prose, code,
tables and numbers, and up to 3.2 times for Russian. Only random letters, such
as Base64, take more tokens than estimated.
"""

import re
from typing import Iterator, Tuple

#: Three letters with the space before them, two digits, white space, or a
#: single other character.
_PIECE = re.compile(r" ?[A-Za-z]{1,3}|[0-9]{1,2}|\s+|.")


def _costs(text: str) -> Iterator[Tuple[int, float]]:
    """Where each piece of ``text`` starts, and its tokens."""
    for match in _PIECE.finditer(text):
        piece = match.group()
        if piece.isascii():
            tokens = 1.0
        elif piece > "\uffff":  # emoji and rare scripts
            tokens = 3.0
        else:
            tokens = len(piece.encode("utf-8", "replace")) / 2
        yield match.start(), tokens


def estimate_tokens(text: str) -> int:
    """The most tokens that ``text`` is expected to take."""
    return round(sum(tokens for _, tokens in _costs(text)))


def leading_text(text: str, max_tokens: int) -> str:
    """As much of the start of ``text`` as fits in ``max_tokens``."""
    used = 0.0
    for start, tokens in _costs(text):
        used += tokens
        if used > max_tokens:
            return text[:start]
    return text
