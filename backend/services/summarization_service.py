"""
Document Summarization Service.

Provides extractive summarization based on sentence scoring.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ExtractiveSummary:
    """An extractive summary, and whether it actually summarised anything.

    ``is_verbatim`` is the distinction the caller cannot otherwise make. When a
    document has fewer sentences than the requested summary length there is
    nothing to select, so the text is returned unchanged — correct, but it must
    not be presented as a summary of itself. Invoices, forms and receipts hit
    this constantly: they are tabular, not prose, so the sentence splitter
    finds almost no boundaries in them.
    """

    text: str
    is_verbatim: bool


class ExtractiveSummarizer:
    """Extractive summarization using sentence scoring."""

    def __init__(self):
        """Initialize extractive summarizer."""
        self._stopwords = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "as",
            "this",
            "that",
            "these",
            "those",
            "it",
        }

    def summarize(
        self,
        text: str,
        num_sentences: int = 5,
        focus_keywords: Optional[List[str]] = None,
    ) -> str:
        """Extract the most important sentences.

        Returns the summary text only. Callers that need to know whether the
        text was actually compressed should use :meth:`summarize_detailed`.

        Args:
            text: Document text to summarize.
            num_sentences: Number of sentences to extract.
            focus_keywords: Keywords to boost sentence scores.

        Returns:
            Extractive summary.
        """
        return self.summarize_detailed(text, num_sentences, focus_keywords).text

    def summarize_detailed(
        self,
        text: str,
        num_sentences: int = 5,
        focus_keywords: Optional[List[str]] = None,
    ) -> ExtractiveSummary:
        """Extract the most important sentences, reporting what was done.

        Args:
            text: Document text to summarize.
            num_sentences: Number of sentences to extract.
            focus_keywords: Keywords to boost sentence scores.

        Returns:
            The summary, flagged ``is_verbatim`` when the document was too
            short to compress and is returned unchanged.
        """
        sentences = self._split_sentences(text)
        if len(sentences) <= num_sentences:
            # Nothing to select from. Returning the text is right; claiming it
            # is a summary is not.
            return ExtractiveSummary(text=text, is_verbatim=True)

        # Score sentences
        word_freq = self._calculate_word_frequencies(text)
        scores = []

        for i, sent in enumerate(sentences):
            score = self._score_sentence(sent, word_freq, focus_keywords)
            # Boost early sentences slightly (position bias)
            position_boost = 1.0 + (0.1 * (1 - i / len(sentences)))
            scores.append((i, sent, score * position_boost))

        # Select top sentences
        scores.sort(key=lambda x: x[2], reverse=True)
        selected = sorted(scores[:num_sentences], key=lambda x: x[0])

        return ExtractiveSummary(
            text=" ".join(sent for _, sent, _ in selected), is_verbatim=False
        )

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 20]

    def _calculate_word_frequencies(self, text: str) -> Dict[str, float]:
        """Calculate normalized word frequencies."""
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        words = [w for w in words if w not in self._stopwords]

        freq = {}
        for word in words:
            freq[word] = freq.get(word, 0) + 1

        if freq:
            max_freq = max(freq.values())
            freq = {k: v / max_freq for k, v in freq.items()}

        return freq

    def _score_sentence(
        self,
        sentence: str,
        word_freq: Dict[str, float],
        focus_keywords: Optional[List[str]] = None,
    ) -> float:
        """Score a sentence based on word importance."""
        words = re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower())

        if not words:
            return 0.0

        score = sum(word_freq.get(w, 0) for w in words) / len(words)

        # Boost for focus keywords
        if focus_keywords:
            for keyword in focus_keywords:
                if keyword.lower() in sentence.lower():
                    score *= 1.5

        return score
