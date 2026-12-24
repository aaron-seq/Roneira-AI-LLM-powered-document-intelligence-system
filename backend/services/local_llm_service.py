"""
Local LLM service using Ollama for document intelligence
"""

# Remove standard logging to enforce structured logging
# import logging
import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from backend.core.config import get_settings
from backend.observability.metrics import get_metrics
from backend.observability.structured_logging import get_logger, with_correlation_id
from backend.services.token_estimate import estimate_tokens, leading_text
from backend.utils.exceptions import LLMUnavailableError

# Initialize structured logger for telemetry
logger = get_logger(__name__)

#: The longest answer. A longer one is cut off and marked so.
REPLY_TOKENS = 1000

#: Kept free for what the model's own template adds: 34 tokens for llama3.2:3b.
_TEMPLATE_TOKENS = 64


@dataclass(frozen=True)
class LLMReply:
    """What the model wrote, and whether the length limit cut it off."""

    text: str
    truncated: bool = False


class LocalLLMService:
    """Local LLM service using Ollama"""

    #: Health is polled, so Ollama is asked for its models at most this often.
    PROBE_INTERVAL_SECONDS = 10.0
    #: Wait longer after a failed answer: the model list cannot disprove it.
    PROBE_COOLDOWN_SECONDS = 30.0
    PROBE_TIMEOUT_SECONDS = 3.0

    def __init__(self):
        self.settings = get_settings()
        self.client = None
        #: True once Ollama has been reached with the configured model installed.
        self.is_initialized = False
        self._runtime_degraded = False
        self._degraded_reason: Optional[str] = None
        self._next_probe_at: float = 0.0
        self.is_downloading = False
        self._pull_task: Optional["asyncio.Task[None]"] = None
        #: The longest context the model was made for, where Ollama tells it.
        self._model_limit: Optional[int] = None

    @property
    def context_window(self) -> int:
        """Tokens that a prompt and its answer may take together."""
        window = self.settings.ollama_num_ctx
        return min(window, self._model_limit or window)

    @property
    def prompt_tokens(self) -> int:
        """Tokens that a prompt may take, so that the answer still fits."""
        return self.context_window - REPLY_TOKENS - _TEMPLATE_TOKENS

    @property
    def is_available(self) -> bool:
        """True when initialized and not degraded by a recent runtime error."""
        return self.is_initialized and not self._runtime_degraded

    @property
    def degraded_reason(self) -> Optional[str]:
        """Safe explanation of why the LLM is unavailable or degraded."""
        return self._degraded_reason

    async def check_recovery(self) -> bool:
        """Ask Ollama again if the last answer is old, and return availability.

        This also notices that Ollama stopped, or was started after the app.
        """
        if self.client is None or time.monotonic() < self._next_probe_at:
            return self.is_available
        # Set before asking, so requests arriving meanwhile use the last result.
        self._next_probe_at = time.monotonic() + self.PROBE_INTERVAL_SECONDS
        problem = await self._find_problem()
        if problem is None:
            self._mark_available()
        else:
            self._mark_degraded(problem, self.PROBE_INTERVAL_SECONDS)
        return self.is_available

    def _mark_available(self) -> None:
        if not self.is_available:
            logger.info(f"Local LLM service available ({self.settings.ollama_model})")
        self.is_initialized = True
        self._runtime_degraded = False
        self._degraded_reason = None
        self._next_probe_at = time.monotonic() + self.PROBE_INTERVAL_SECONDS

    def _mark_degraded(self, reason: str, retry_after: float) -> None:
        if reason != self._degraded_reason:
            logger.warning(
                f"Local LLM service unavailable: {reason}. Documents can still be "
                "searched, without answers or generated summaries"
            )
        self._runtime_degraded = True
        self._degraded_reason = reason
        self._next_probe_at = time.monotonic() + retry_after

    @with_correlation_id
    async def initialize(self):
        """Connect to Ollama and start to download the model if it is missing.

        Ollama is optional, so a failure here never stops the app. Callers that
        share this service may each call it; only the first call does the work.
        """
        if self.client is not None:
            return
        self.client = httpx.AsyncClient(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.ollama_timeout,
        )

        with logger.timed("llm_initialization_check"):
            problem = await self._find_problem()
            if problem == self._model_missing:
                # Not awaited: it can take minutes, and the server answers no
                # request, not even a health check, until this returns.
                self.is_downloading = True
                self._pull_task = asyncio.create_task(
                    self._pull_model(), name="ollama-pull"
                )
                problem = self._model_missing

        if problem is None:
            self._mark_available()
        else:
            self._mark_degraded(problem, self.PROBE_INTERVAL_SECONDS)

    @property
    def _model_missing(self) -> str:
        model = self.settings.ollama_model
        if self.is_downloading:
            return f"Ollama is downloading the model {model}"
        return f"The model is not installed in Ollama (run: ollama pull {model})"

    async def _find_problem(self) -> Optional[str]:
        """Ask Ollama for its models. Returns what is wrong, or None."""
        try:
            response = await asyncio.wait_for(
                self.client.get("/api/tags"), self.PROBE_TIMEOUT_SECONDS
            )
            if response.status_code != 200:
                return f"Ollama returned HTTP {response.status_code}"
            installed = {model["name"]: model for model in response.json()["models"]}
        except Exception as exc:
            logger.debug("Could not list Ollama models", error=repr(exc))
            # The public health page shows this, so it must not hold the address.
            return "No LLM reachable at the address in OLLAMA_BASE_URL"

        # Ollama adds ":latest" to a name given without a tag.
        wanted = self.settings.ollama_model
        found = installed.get(wanted) or installed.get(f"{wanted}:latest")
        if found is None:
            return self._model_missing
        self._model_limit = (found.get("details") or {}).get("context_length")
        return None

    async def _pull_model(self) -> None:
        """Download the configured model, then check whether it arrived."""
        model = self.settings.ollama_model
        logger.info(f"Pulling model {model}...")
        try:
            response = await self.client.post("/api/pull", json={"name": model})
            # The body is one JSON object per line. A failure is one of those
            # lines, sent with HTTP 200.
            for line in response.text.splitlines():
                if error := json.loads(line).get("error"):
                    logger.error(f"Ollama could not pull {model}: {error}")
        except Exception as exc:
            logger.error(f"Error pulling model {model}", error=repr(exc))
        finally:
            self.is_downloading = False
        self._next_probe_at = 0.0
        await self.check_recovery()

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
                reply = await self._generate_response(prompt, as_json=True)

            # Parse and structure the response
            enhanced_data = await self._parse_ai_response(reply.text, extracted_text)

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
        room = self.prompt_tokens - estimate_tokens(self._analysis_prompt("", metadata))
        return self._analysis_prompt(leading_text(text[:4000], room), metadata)

    @staticmethod
    def _analysis_prompt(text: str, metadata: Dict[str, Any]) -> str:
        return f"""
You are an expert document analyst. Analyze the following document and provide structured insights.

Document Text:
{text}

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

    async def _generate_response(self, prompt: str, *, as_json: bool = False) -> LLMReply:
        """Generate response from local LLM with runtime degradation tracking.

        ``as_json`` lets Ollama allow only valid JSON. A small model told so in
        the prompt alone sometimes leaves out the last brace.
        """
        reason: Optional[str] = None
        started = time.perf_counter()
        outcome = "error"
        body: Dict[str, Any] = {}
        try:
            payload = {
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                # Refuse a prompt that is too long. By default Ollama drops half
                # of the context window, sources first, and says nothing.
                "truncate": False,
                "shift": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for more consistent results
                    "top_p": 0.9,
                    "num_ctx": self.context_window,
                    "num_predict": REPLY_TOKENS,
                },
            }

            if as_json:
                payload["format"] = "json"

            response = await self.client.post("/api/generate", json=payload)

            if response.status_code == 400 and "context" in response.text:
                raise self._prompt_too_long(response.text)
            if response.status_code != 200:
                reason = f"Ollama returned HTTP {response.status_code}"
                raise RuntimeError(f"{reason}: {response.text}")

            body = response.json()
            # An older Ollama does not know "truncate". A word takes at least one
            # token, so fewer tokens than words means that it left some out.
            words, read = len(prompt.split()), body.get("prompt_eval_count")
            if read and read < words:
                raise self._prompt_too_long(f"read {read} tokens of {words} words")

            text = body.get("response")
            self._mark_available()
            outcome = "success"
            return LLMReply(
                text=text if isinstance(text, str) else "",
                truncated=body.get("done_reason") == "length",
            )

        except LLMUnavailableError:
            self._mark_available()  # it answered, only not this prompt
            raise
        except Exception as exc:
            if isinstance(exc, httpx.TimeoutException):
                reason = "Ollama request timed out"
                outcome = "timeout"
            elif isinstance(exc, httpx.HTTPError):
                reason = f"Ollama transport error ({type(exc).__name__})"
            self._mark_degraded(
                reason or f"Ollama error ({type(exc).__name__})",
                self.PROBE_COOLDOWN_SECONDS,
            )
            logger.error("Error generating LLM response", exc_info=True)
            raise
        finally:
            get_metrics().record_llm_request(
                provider="ollama",
                model=self.settings.ollama_model,
                latency_seconds=time.perf_counter() - started,
                status=outcome,
                # Ollama leaves the prompt count out when the prompt was cached.
                prompt_tokens=body.get("prompt_eval_count") or 0,
                completion_tokens=body.get("eval_count") or 0,
            )

    def _prompt_too_long(self, ollama_said: str) -> LLMUnavailableError:
        """The error for a prompt that Ollama did not read to the end."""
        logger.error(
            "The prompt does not fit in the model's context window",
            context_window=self.context_window,
            ollama_said=ollama_said,
        )
        return LLMUnavailableError(
            "The conversation is too long for the language model. Start a new one, "
            "or ask a shorter question."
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
            # json.loads accepts half of a surrogate pair, which no response can
            # carry later.
            parsed_response = json.loads(
                json.dumps(parsed_response, ensure_ascii=False).encode("utf-8", "replace")
            )
            if not isinstance(parsed_response, dict):
                raise json.JSONDecodeError("Expected JSON object", cleaned, 0)

            raw_confidence = parsed_response.get("confidence")
            # json.loads accepts NaN, which no JSON response can carry later.
            confidence = (
                float(raw_confidence)
                if isinstance(raw_confidence, (int, float))
                and not isinstance(raw_confidence, bool)
                and 0 <= raw_confidence <= 1
                else None
            )

            # The model may return any type for any field, so a value of the
            # wrong type counts as missing.
            def field(name: str, default: Any) -> Any:
                value = parsed_response.get(name)
                return value if isinstance(value, type(default)) else default

            enhanced_data = {
                "enhanced_text": original_text,
                "summary": field("summary", ""),
                "key_points": field("key_points", []),
                "document_type": field("document_type", "Unknown"),
                "entities": field("entities", []),
                "sentiment": field("sentiment", "neutral"),
                "urgency": field("urgency", "medium"),
                "action_items": field("action_items", []),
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

    async def generate_chat_response(self, prompt: str) -> LLMReply:
        """Generate a direct text response for chat conversations.

        Unlike enhance_document_data which returns structured JSON,
        this method returns raw text suitable for conversational AI.

        Raises:
            LLMUnavailableError: the model is not reachable, generation failed,
                or the reply was empty. Raised, so that a failure is never
                shown and cited as an answer.
        """
        if not self.is_initialized and not await self.check_recovery():
            raise LLMUnavailableError(
                "The language model is still being downloaded, so answers cannot be "
                "written yet."
                if self.is_downloading
                else "The language model is not available, so answers cannot be written."
            )

        try:
            reply = await self._generate_response(prompt)
        except LLMUnavailableError:
            raise
        except Exception as e:
            # The exception text can carry the configured endpoint URL, so it
            # is logged, never returned to the caller.
            logger.error(f"Error generating chat response: {e}")
            raise LLMUnavailableError(
                "The language model failed while generating a response.",
                original_error=e,
            ) from e

        if not reply.text.strip():
            # A thinking model can use up its length limit before it answers.
            logger.warning("The language model returned an empty answer")
            raise LLMUnavailableError("The language model returned an empty answer.")
        return reply

    async def close(self):
        """Stop a download that is still running and close the HTTP client."""
        if self._pull_task is not None:
            self._pull_task.cancel()
            await asyncio.gather(self._pull_task, return_exceptions=True)
            self._pull_task = None
        if self.client:
            await self.client.aclose()
            self.client = None
            self.is_initialized = False
            logger.info("Local LLM service closed")
