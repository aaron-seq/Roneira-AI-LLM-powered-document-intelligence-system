"""
Enhanced PII Detection Service.

Provides pattern-based detection of personally identifiable information (PII)
across multiple categories.
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import List

from backend.services.entity_extraction_service import EMAIL_PATTERN

logger = logging.getLogger(__name__)


class PIIType(str, Enum):
    """Types of PII that can be detected."""

    SSN = "SSN"  # Social Security Number
    CREDIT_CARD = "CREDIT_CARD"  # Credit card numbers
    EMAIL = "EMAIL"  # Email addresses
    PHONE = "PHONE"  # Phone numbers
    NAME = "NAME"  # Person names
    ADDRESS = "ADDRESS"  # Physical addresses
    DATE_OF_BIRTH = "DOB"  # Date of birth
    PASSPORT = "PASSPORT"  # Passport numbers
    DRIVERS_LICENSE = "DL"  # Driver's license
    BANK_ACCOUNT = "BANK_ACCOUNT"  # Bank account numbers
    IP_ADDRESS = "IP_ADDRESS"  # IP addresses


@dataclass
class PIIMatch:
    """A detected PII match.

    Attributes:
        pii_type: Type of PII detected.
        start_pos: Start position in text.
        end_pos: End position in text.
        confidence: Detection confidence (0-1).
    """

    pii_type: PIIType
    start_pos: int
    end_pos: int
    confidence: float = 1.0


class PIIDetector:
    """Pattern-based PII detection."""

    def __init__(self):
        """Initialize PII detector with patterns."""
        self._patterns = {
            PIIType.SSN: [
                (r"\b\d{3}-\d{2}-\d{4}\b", 0.95),
                (r"\b\d{9}\b", 0.7),  # Lower confidence for 9 digits
            ],
            PIIType.CREDIT_CARD: [
                (
                    r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b",
                    0.95,
                ),
                (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", 0.85),
            ],
            PIIType.EMAIL: [
                (EMAIL_PATTERN, 0.98),
            ],
            PIIType.PHONE: [
                (r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", 0.90),
                (r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", 0.85),
            ],
            PIIType.IP_ADDRESS: [
                (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0.90),
                (r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b", 0.90),  # IPv6
            ],
            PIIType.DATE_OF_BIRTH: [
                (
                    r"\b(?:dob|date\s+of\s+birth|birthdate)[:\s]+\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
                    0.95,
                ),
                (r"\b(?:born|birthday)[:\s]+\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", 0.90),
            ],
            PIIType.PASSPORT: [
                (
                    r"\bpassport(?:\s+(?:no\.?|num\.?|number|#))?[:\s#-]*(?-i:[A-Z]{1,2}\d{6,9})\b",
                    0.85,
                ),
            ],
            PIIType.DRIVERS_LICENSE: [
                (r"\b(?:DL|driver\'?s?\s*license)[:\s#]*[A-Z0-9-]{5,15}\b", 0.85),
            ],
            PIIType.BANK_ACCOUNT: [
                (r"\b(?:account|acct)[:\s#]*\d{8,17}\b", 0.85),
                (r"\b(?:routing)[:\s#]*\d{9}\b", 0.90),
            ],
            PIIType.ADDRESS: [
                (
                    r"\b\d+\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\.?\b",
                    0.80,
                ),
            ],
        }

        # Common name patterns (lower confidence)
        self._name_patterns = [
            (r"\b(?:Mr|Mrs|Ms|Dr|Prof)\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", 0.85),
        ]

    def detect(self, text: str) -> List[PIIMatch]:
        """Detect PII in text.

        Args:
            text: Text to scan for PII.

        Returns:
            List of PII matches found.
        """
        matches = []

        # Check standard patterns
        for pii_type, patterns in self._patterns.items():
            for pattern, confidence in patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    # Validate match (e.g., Luhn for credit cards)
                    if self._validate_match(pii_type, match.group()):
                        matches.append(
                            PIIMatch(
                                pii_type=pii_type,
                                start_pos=match.start(),
                                end_pos=match.end(),
                                confidence=confidence,
                            )
                        )

        # Check name patterns
        for pattern, confidence in self._name_patterns:
            for match in re.finditer(pattern, text):
                matches.append(
                    PIIMatch(
                        pii_type=PIIType.NAME,
                        start_pos=match.start(),
                        end_pos=match.end(),
                        confidence=confidence,
                    )
                )

        return self._deduplicate_matches(matches)

    def _validate_match(self, pii_type: PIIType, text: str) -> bool:
        """Validate a match with additional checks."""
        if pii_type == PIIType.CREDIT_CARD:
            return self._luhn_check(text)
        if pii_type == PIIType.IP_ADDRESS:
            return self._valid_ip(text)
        return True

    def _luhn_check(self, num_str: str) -> bool:
        """Validate credit card number using Luhn algorithm."""
        digits = re.sub(r"\D", "", num_str)
        if len(digits) < 13 or len(digits) > 19:
            return False

        total = 0
        for i, digit in enumerate(reversed(digits)):
            d = int(digit)
            if i % 2 == 1:
                d *= 2
                if d > 9:
                    d -= 9
            total += d

        return total % 10 == 0

    def _valid_ip(self, ip_str: str) -> bool:
        """Validate IP address."""
        parts = ip_str.split(".")
        if len(parts) != 4:
            return False

        try:
            return all(0 <= int(p) <= 255 for p in parts)
        except ValueError:
            return False

    def _deduplicate_matches(self, matches: List[PIIMatch]) -> List[PIIMatch]:
        """Remove overlapping matches, keeping highest confidence."""
        if not matches:
            return []

        # Sort by start position, then by confidence (descending)
        sorted_matches = sorted(matches, key=lambda m: (m.start_pos, -m.confidence))

        result = []
        last_end = -1

        for match in sorted_matches:
            if match.start_pos >= last_end:
                result.append(match)
                last_end = match.end_pos

        return result
