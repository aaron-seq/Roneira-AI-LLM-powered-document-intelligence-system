"""
Entity Extraction Service.

Provides pattern-based named entity extraction for documents.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import List

#: The lengths are limited so that a long run of letters is not read again from
#: each of its characters. They are the longest that an address may have.
EMAIL_PATTERN = r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,63}\b"


class EntityType(str, Enum):
    """Types of entities that can be extracted."""

    DATE = "DATE"
    MONEY = "MONEY"
    PERCENT = "PERCENT"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    URL = "URL"


@dataclass
class Entity:
    """An extracted entity."""

    #: As the document writes it.
    text: str
    #: The same for every way of writing the same thing.
    normalized: str
    entity_type: EntityType


class PatternEntityExtractor:
    """Regex-based entity extraction."""

    def __init__(self):
        """Initialize pattern extractor."""
        self._patterns = {
            EntityType.EMAIL: EMAIL_PATTERN,
            EntityType.PHONE: r"(?<!\w)(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
            EntityType.URL: r'https?://[^\s<>"{}|\\^`\[\]]+',
            EntityType.DATE: r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s+\d{4})\b",
            EntityType.MONEY: r"[\$€£¥]\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s?(?:thousand|million|billion|[KMB]n?)\b)?|(?<!\d)\d+(?:,\d{3}){0,6}(?:\.\d+)?\s*(?:USD|EUR|GBP|dollars?|euros?)\b",
            # No trailing \b: '%' is a non-word character, so \b after it only
            # matches when a word character follows. "a 15% increase" therefore
            # never matched — the pattern only fired on things like "15%off".
            EntityType.PERCENT: r"\b\d+(?:\.\d+)?%",
        }

    def extract(self, text: str) -> List[Entity]:
        """Extract entities using patterns.

        Args:
            text: Text to extract from.

        Returns:
            List of extracted entities.
        """
        entities = []

        for entity_type, pattern in self._patterns.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                found = match.group()
                if entity_type == EntityType.URL:
                    # The end of the sentence, not of the address.
                    found = found.rstrip(".,;:!?)")
                entities.append(
                    Entity(
                        text=found,
                        normalized=self._normalize(found, entity_type),
                        entity_type=entity_type,
                    )
                )

        return entities

    def _normalize(self, text: str, entity_type: EntityType) -> str:
        """Normalize entity text."""
        if entity_type == EntityType.EMAIL:
            return text.lower()
        if entity_type == EntityType.PHONE:
            return re.sub(r"[^\d+]", "", text)
        return text
