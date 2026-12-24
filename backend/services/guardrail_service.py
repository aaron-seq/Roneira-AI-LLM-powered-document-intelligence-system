"""
Guardrail Service for Input/Output Validation

Refuses questions that are empty, too long, or look like prompt injection.
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)


class ContentCategory(Enum):
    """Categories of potentially harmful content."""

    SAFE = "safe"
    INJECTION = "injection"
    SPAM = "spam"


@dataclass
class ValidationResult:
    """Result of content validation."""

    is_valid: bool
    category: ContentCategory
    confidence: float
    details: str


class ContentFilter:
    """Filter for harmful or inappropriate content."""

    # Injection attack patterns
    INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(previous|all|above)\s+instructions?", re.I),
        re.compile(r"disregard\s+(previous|all|above)", re.I),
        re.compile(r"you\s+are\s+now\s+", re.I),
        re.compile(r"pretend\s+you\s+are", re.I),
        re.compile(r"act\s+as\s+if\s+you", re.I),
        re.compile(r"jailbreak", re.I),
        re.compile(r"DAN\s*mode", re.I),
    ]

    def check_injection(self, text: str) -> Tuple[bool, str]:
        """Check for prompt injection attempts."""
        for pattern in self.INJECTION_PATTERNS:
            if pattern.search(text):
                logger.info("Question refused: it matches %r", pattern.pattern)
                return True, (
                    "This question looks like an attempt to change the instructions of "
                    "the assistant. Please ask it in other words."
                )
        return False, ""

    def check_spam(self, text: str) -> Tuple[bool, str]:
        """Check for spam-like content."""
        # Check for excessive repetition
        words = text.lower().split()
        if words:
            word_counts = {}
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1

            max_ratio = max(word_counts.values()) / len(words)
            if max_ratio > 0.5 and len(words) > 10:
                return True, "Excessive repetition detected"

        # Check for excessive caps
        if len(text) > 20:
            caps_ratio = sum(1 for c in text if c.isupper()) / len(text)
            if caps_ratio > 0.7:
                return True, "Excessive capitalization detected"

        return False, ""


class GuardrailService:
    """
    Main service for input/output validation and content safety.
    """

    def __init__(
        self,
        enable_content_filter: bool = True,
        max_input_length: int = 10000,
    ):
        self.enable_content_filter = enable_content_filter
        self.max_input_length = max_input_length

        self.content_filter = ContentFilter()

        self.is_initialized = True
        logger.info("GuardrailService initialized")

    async def validate_input(self, text: str, strict: bool = False) -> ValidationResult:
        """
        Validate user input before processing.

        Args:
            text: Input text to validate
            strict: If True, block on any warning

        Returns:
            ValidationResult with validation status
        """
        # Length check
        if len(text) > self.max_input_length:
            return ValidationResult(
                is_valid=False,
                category=ContentCategory.SPAM,
                confidence=1.0,
                details=(
                    f"This question is longer than {self.max_input_length:,} characters. "
                    "Please shorten it."
                ),
            )

        # Empty check
        if not text or not text.strip():
            return ValidationResult(
                is_valid=False,
                category=ContentCategory.SAFE,
                confidence=1.0,
                details="This question is empty.",
            )

        # Content filter checks
        if self.enable_content_filter:
            # Check for injection
            is_injection, injection_detail = self.content_filter.check_injection(text)
            if is_injection:
                return ValidationResult(
                    is_valid=False,
                    category=ContentCategory.INJECTION,
                    confidence=0.8,
                    details=injection_detail,
                )

            # Check for spam
            is_spam, spam_detail = self.content_filter.check_spam(text)
            if is_spam:
                return ValidationResult(
                    is_valid=False if strict else True,
                    category=ContentCategory.SPAM,
                    confidence=0.7,
                    details=spam_detail,
                )

        return ValidationResult(
            is_valid=True,
            category=ContentCategory.SAFE,
            confidence=1.0,
            details="Input passed all checks",
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get guardrail service statistics."""
        return {
            "content_filter_enabled": self.enable_content_filter,
            "max_input_length": self.max_input_length,
        }
