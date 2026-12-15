"""
Entity Extraction Service.

Provides pattern-based named entity extraction for documents.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class EntityType(str, Enum):
    """Types of entities that can be extracted."""

    PERSON = "PERSON"
    ORGANIZATION = "ORG"
    LOCATION = "LOCATION"
    DATE = "DATE"
    MONEY = "MONEY"
    PERCENT = "PERCENT"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    URL = "URL"
    PRODUCT = "PRODUCT"
    EVENT = "EVENT"
    CUSTOM = "CUSTOM"


@dataclass
class Entity:
    """An extracted entity.

    Attributes:
        text: Entity text as found in document.
        normalized: Normalized/canonical form.
        entity_type: Type of entity.
        confidence: Extraction confidence (0-1).
        start_pos: Start position in original text.
        end_pos: End position in original text.
        metadata: Additional entity metadata.
    """

    text: str
    normalized: str
    entity_type: EntityType
    confidence: float = 1.0
    start_pos: int = 0
    end_pos: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "normalized": self.normalized,
            "type": self.entity_type.value,
            "confidence": self.confidence,
            "position": {"start": self.start_pos, "end": self.end_pos},
            "metadata": self.metadata,
        }


class PatternEntityExtractor:
    """Regex-based entity extraction."""

    def __init__(self):
        """Initialize pattern extractor."""
        self._patterns = {
            EntityType.EMAIL: r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            EntityType.PHONE: r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
            EntityType.URL: r'https?://[^\s<>"{}|\\^`\[\]]+',
            EntityType.DATE: r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
            EntityType.MONEY: r"[\$€£¥]\s*\d+(?:,\d{3})*(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:USD|EUR|GBP|dollars?|euros?)",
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
                entity = Entity(
                    text=match.group(),
                    normalized=self._normalize(match.group(), entity_type),
                    entity_type=entity_type,
                    confidence=0.95,
                    start_pos=match.start(),
                    end_pos=match.end(),
                )
                entities.append(entity)

        return entities

    def _normalize(self, text: str, entity_type: EntityType) -> str:
        """Normalize entity text."""
        if entity_type == EntityType.EMAIL:
            return text.lower()
        if entity_type == EntityType.PHONE:
            return re.sub(r"[^\d+]", "", text)
        if entity_type == EntityType.URL:
            return text.lower()
        return text
