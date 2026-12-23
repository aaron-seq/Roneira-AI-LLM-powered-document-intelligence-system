"""
Local LLM service using Ollama for document intelligence
"""

# Remove standard logging to enforce structured logging
# import logging
import json
import re
import time
from typing import Any, Dict, Optional

import httpx

from backend.core.config import get_settings
from backend.observability.metrics import get_metrics
from backend.observability.structured_logging import get_logger, with_correlation_id
from backend.utils.exceptions import LLMUnavailableError

# Initialize structured logger for telemetry
logger = get_logger(__name__)


class LocalLLMService:
    """Local LLM service using Ollama"""

    PROBE_COOLDOWN_SECONDS = 30.0

    def __init__(self):
        self.settings = get_settings()
        self.client = None
        self.is_initialized = False
        self._runtime_degraded = False
        self._degraded_reason: Optional[str] = None
        self._degraded_since: float = 0.0

    @property
    def is_available(self) -> bool:
        """True when initialized and not degraded by a recent runtime error."""
        return self.is_initialized and not self._runtime_degraded

    @property
    def degraded_reason(self) -> Optional[str]:
        """Safe explanation of why the LLM is unavailable or degraded."""
        return self._degraded_reason

    async def check_recovery(self) -> bool:
        """Re-probe Ollama after cooldown when runtime degradation latched."""
        if not self.is_initialized or not self._runtime_degraded or not self.client:
            return self.is_available
        if (time.monotonic() - self._degraded_since) < self.PROBE_COOLDOWN_SECONDS:
            return False
        try:
            response = await self.client.get("/api/tags")
            if response.status_code == 200:
                self._runtime_degraded = False
                self._degraded_reason = None
                self._degraded_since = 0.0
                return True
            self._degraded_since = time.monotonic()
            self._degraded_reason = f"Ollama returned HTTP {response.status_code}"
        except Exception as exc:
            self._degraded_since = time.monotonic()
            self._degraded_reason = f"Ollama probe error ({type(exc).__name__})"
        return False

    @with_correlation_id
    async def initialize(self):
        """Initialize the local LLM service with connection checks."""
        # WHY: We wrap this in a try/except to prevent the entire backend from crashing
        # if the optional LLM service (Ollama) is down. This ensures "Graceful Degradation".
        try:
            self.client = httpx.AsyncClient(
                base_url=self.settings.ollama_base_url,
                timeout=self.settings.ollama_timeout,
            )

            # Test connection and model availability
            with logger.timed("llm_initialization_check"):
                await self._check_model_availability()

            self.is_initialized = True
            self._runtime_degraded = False
            self._degraded_reason = None
            logger.info(
                "✅ Local LLM service initialized", model=self.settings.ollama_model
            )

        except Exception as e:
            # Critical: Log full stack trace for debugging
            logger.error(
                "❌ Failed to initialize local LLM service",
                exc_info=True,
                error_type=type(e).__name__,
            )
            logger.warning(
                "⚠️ Application will continue in DEGRADED mode (No AI features)"
            )
            self.is_initialized = False
            self._runtime_degraded = False
            self._degraded_reason = None
            # as per requirement: Do NOT raise exception to allow app to start

    async def _check_model_availability(self):
        """Check if the specified model is available"""
        try:
            response = await self.client.get("/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model["name"] for model in models]

                if self.settings.ollama_model not in model_names:
                    logger.warning(
                        f"Model {self.settings.ollama_model} not found. Available models: {model_names}"
                    )
                    logger.info(f"Pulling model {self.settings.ollama_model}...")
                    await self._pull_model()
                else:
                    logger.info(f"Model {self.settings.ollama_model} is available")
            else:
                raise Exception(f"Failed to check models: {response.status_code}")

        except Exception as e:
            logger.error(f"Error checking model availability: {e}")
            raise

    async def _pull_model(self):
        """Pull the model if not available"""
        try:
            response = await self.client.post(
                "/api/pull", json={"name": self.settings.ollama_model}
            )

            if response.status_code == 200:
                logger.info(f"Successfully pulled model {self.settings.ollama_model}")
            else:
                raise Exception(f"Failed to pull model: {response.status_code}")

        except Exception as e:
            logger.error(f"Error pulling model: {e}")
            raise

    @with_correlation_id
    async def enhance_document_data(
        self, extracted_text: str, document_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Enhance extracted document data with AI insights using structured prompts."""
        if not self.is_initialized:
            logger.warning("LLM service not initialized, returning basic processing")
            return {
                "enhanced_text": extracted_text,
                "summary": "",
                "key_points": [],
                "entities": [],
                "confidence": None,
                "enrichment": "unavailable",
            }

        try:
            # Create a comprehensive prompt for document analysis
            prompt = self._create_document_analysis_prompt(
                extracted_text, document_metadata
            )

            # Generate AI response with timing telemetry
            # WHY: We time this specific call because LLM inference is the most expensive operation
            # and we need to monitor latency trends.
            with logger.timed("llm_inference_enhance_data"):
                ai_response = await self._generate_response(prompt)

            # Parse and structure the response
            enhanced_data = await self._parse_ai_response(ai_response, extracted_text)

            return enhanced_data

        except Exception as e:
            logger.error(
                "Error enhancing document data",
                error_type=type(e).__name__,
                error=str(e),
            )
            return {
                "enhanced_text": extracted_text,
                "summary": "",
                "key_points": [],
                "entities": [],
                "confidence": None,
                "enrichment": "unavailable",
            }

    def _create_document_analysis_prompt(
        self, text: str, metadata: Dict[str, Any]
    ) -> str:
        """Create a comprehensive prompt for document analysis"""

        prompt = f"""
You are an expert document analyst. Analyze the following document and provide structured insights.

Document Text:
{text[:4000]}

Document Metadata:
- Filename: {metadata.get("filename", "Unknown")}
- File Type: {metadata.get("file_type", "Unknown")}
- Pages: {metadata.get("pages", "Unknown")}

Please provide your analysis in the following JSON format:
{{
    "summary": "A concise 2-3 sentence summary of the document's main content",
    "key_points": ["Important point 1", "Important point 2", "Important point 3"],
    "document_type": "Type of document (e.g., contract, report, invoice, letter)",
    "entities": [
        {{"type": "person", "value": "John Doe"}},
        {{"type": "organization", "value": "Company Name"}},
        {{"type": "date", "value": "2025-01-01"}},
        {{"type": "amount", "value": "$1,000"}}
    ],
    "sentiment": "positive/neutral/negative",
    "urgency": "low/medium/high",
    "action_items": ["Action 1", "Action 2"],
    "confidence": 0.85
}}

Respond ONLY with valid JSON, no additional text.
"""
        return prompt

    async def _generate_response(self, prompt: str) -> str:
        """Generate response from local LLM with runtime degradation tracking."""
        if self.client is None:
            self._runtime_degraded = True
            self._degraded_reason = "LLM client is not initialized"
            raise RuntimeError(self._degraded_reason)

        started = time.perf_counter()
        outcome = "error"
        result: Dict[str, Any] = {}
        try:
            payload = {
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for more consistent results
                    "top_p": 0.9,
                    "num_predict": 1000,  # Limit response length
                },
            }

            response = await self.client.post("/api/generate", json=payload)

            if response.status_code == 200:
                self._runtime_degraded = False
                self._degraded_reason = None
                self._degraded_since = 0.0
                result = response.json()
                answer = result.get("response", "")
                outcome = "success"
                return answer

            self._runtime_degraded = True
            self._degraded_reason = f"Ollama returned HTTP {response.status_code}"
            self._degraded_since = time.monotonic()
            logger.error(
                "LLM generation failed",
                status_code=response.status_code,
                response_text=response.text,
            )
            raise Exception(
                f"LLM generation failed: {response.status_code} - {response.text}"
            )

        except httpx.TimeoutException:
            outcome = "timeout"
            self._runtime_degraded = True
            self._degraded_reason = "Ollama request timed out"
            self._degraded_since = time.monotonic()
            logger.error("Error generating LLM response", exc_info=True)
            raise
        except httpx.HTTPError as exc:
            self._runtime_degraded = True
            self._degraded_reason = f"Ollama transport error ({type(exc).__name__})"
            self._degraded_since = time.monotonic()
            logger.error("Error generating LLM response", exc_info=True)
            raise
        except Exception as exc:
            self._runtime_degraded = True
            if not self._degraded_reason:
                self._degraded_reason = f"Ollama error ({type(exc).__name__})"
            self._degraded_since = time.monotonic()
            logger.error("Error generating LLM response", exc_info=True)
            raise
        finally:
            get_metrics().record_llm_request(
                provider="ollama",
                model=self.settings.ollama_model,
                latency_seconds=time.perf_counter() - started,
                status=outcome,
                # Ollama leaves the prompt count out when the prompt was cached.
                prompt_tokens=result.get("prompt_eval_count") or 0,
                completion_tokens=result.get("eval_count") or 0,
            )

    async def _parse_ai_response(
        self, ai_response: str, original_text: str
    ) -> Dict[str, Any]:
        """Parse and validate AI response"""
        try:
            cleaned = ai_response.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
                cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()

            parsed_response = json.loads(cleaned)
            if not isinstance(parsed_response, dict):
                raise json.JSONDecodeError("Expected JSON object", cleaned, 0)

            raw_confidence = parsed_response.get("confidence")
            confidence = (
                float(raw_confidence)
                if isinstance(raw_confidence, (int, float))
                else None
            )

            # Validate required fields and add defaults
            enhanced_data = {
                "enhanced_text": original_text,
                "summary": parsed_response.get("summary", ""),
                "key_points": parsed_response.get("key_points", []),
                "document_type": parsed_response.get("document_type", "Unknown"),
                "entities": parsed_response.get("entities", []),
                "sentiment": parsed_response.get("sentiment", "neutral"),
                "urgency": parsed_response.get("urgency", "medium"),
                "action_items": parsed_response.get("action_items", []),
                "confidence": confidence,
                "word_count": len(original_text.split()),
                "processing_notes": "Enhanced with local LLM analysis",
                "enrichment": "completed",
            }

            return enhanced_data

        except (json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Failed to parse AI response as JSON, using fallback")
            return {
                "enhanced_text": original_text,
                "summary": "",
                "key_points": [],
                "document_type": "Unknown",
                "entities": [],
                "sentiment": "neutral",
                "urgency": "medium",
                "action_items": [],
                "confidence": None,
                "word_count": len(original_text.split()),
                "processing_notes": "Partial processing - AI response could not be parsed",
                "enrichment": "partial",
            }

    async def generate_chat_response(self, prompt: str) -> str:
        """Generate a direct text response for chat conversations.

        Unlike enhance_document_data which returns structured JSON,
        this method returns raw text suitable for conversational AI.

        Raises:
            LLMUnavailableError: the model is not reachable or generation
                failed. Signalled rather than returned so the caller can tell
                a failure from an answer; previously both were plain strings,
                so an apology was cited as a grounded, document-backed answer.
        """
        if not self.is_initialized:
            logger.warning("LLM service not initialized")
            raise LLMUnavailableError(
                "The language model is not running, so answers cannot be written."
            )

        try:
            return await self._generate_response(prompt)
        except Exception as e:
            # The exception text can carry the configured endpoint URL, so it
            # is logged, never returned to the caller.
            logger.error(f"Error generating chat response: {e}")
            raise LLMUnavailableError(
                "The language model failed while generating a response.",
                original_error=e,
            ) from e

    async def close(self):
        """Close the HTTP client"""
        if self.client:
            await self.client.aclose()
            logger.info("Local LLM service closed")
