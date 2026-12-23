"""What the app says about the language model must match what Ollama can do.

A small fake Ollama stands behind the real client, so these tests cover the
requests the service sends as well as how it reads the replies.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from backend.core.config import get_settings
from backend.services import local_llm_service
from backend.services.chat_service import ChatService
from backend.services.local_llm_service import LocalLLMService
from backend.services.vector_store_service import SearchResult
from backend.utils.exceptions import LLMUnavailableError

MODEL = get_settings().ollama_model


class FakeOllama:
    """Answers like Ollama. ``running=False`` refuses the connection."""

    def __init__(self):
        self.running = True
        self.models = [MODEL]
        self.pull = '{"status":"success"}\n'
        self.pulled_model: str | None = None
        self.reply: dict = {"response": "Yes.", "done": True, "done_reason": "stop"}
        self.status = 200
        self.delay = 0.0
        self.calls: list[str] = []
        self.sent: dict = {}

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.running:
            raise httpx.ConnectError("refused", request=request)
        self.calls.append(request.url.path)
        if request.url.path == "/api/tags":
            await asyncio.sleep(self.delay)
            return httpx.Response(
                200, json={"models": [{"name": n} for n in self.models]}
            )
        if request.url.path == "/api/pull":
            if self.pulled_model:
                self.models.append(self.pulled_model)
            return httpx.Response(200, text=self.pull)
        self.sent = json.loads(request.content)
        return httpx.Response(self.status, json=self.reply)


@pytest.fixture
def ollama(monkeypatch) -> FakeOllama:
    fake, real_client = FakeOllama(), httpx.AsyncClient
    monkeypatch.setattr(
        local_llm_service,
        "httpx",
        SimpleNamespace(
            AsyncClient=lambda **kwargs: real_client(
                transport=httpx.MockTransport(fake), **kwargs
            ),
            TimeoutException=httpx.TimeoutException,
            HTTPError=httpx.HTTPError,
        ),
    )
    return fake


async def _started() -> LocalLLMService:
    service = LocalLLMService()
    await service.initialize()
    return service


def _let_the_next_check_run(service: LocalLLMService) -> None:
    service._next_probe_at = 0.0


def _chat(llm: LocalLLMService) -> ChatService:
    """A chat service that always finds one passage."""
    hit = SearchResult(
        chunk_id="doc1_chunk_0",
        document_id="doc1",
        content="The lease ends on 4 March 2027.",
        score=0.9,
        metadata={"filename": "lease.pdf", "page_number": 1},
    )

    async def retrieve(**_):
        return SimpleNamespace(
            results=[hit], context_results=[hit], combined_context=hit.content
        )

    service = ChatService(
        retrieval_service=SimpleNamespace(embeddings_are_real=True, retrieve=retrieve),
        llm_service=llm,
    )
    service.is_initialized = True
    return service


class TestRepliesThatAreNotAnswers:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reply",
        [
            {"response": "", "done": True, "done_reason": "length"},
            {"response": " \n\t", "done": True},
            {"response": None, "done": True},
            {"done": True},
            {"response": "", "thinking": "The user wants the end date.", "done": True},
        ],
        ids=["empty", "blank", "null", "missing", "thinking-only"],
    )
    async def test_an_empty_reply_is_not_a_grounded_answer(self, ollama, reply):
        ollama.reply = reply
        answer = await _chat(await _started()).chat("When does the lease end?")

        assert answer.usage["grounded"] is False
        assert "empty answer" in answer.message
        assert "read them directly" in answer.message
        assert "The user wants" not in answer.message
        assert answer.usage["answer_truncated"] is False

    @pytest.mark.asyncio
    async def test_a_reply_cut_off_by_the_length_limit_says_so(self, ollama):
        ollama.reply = {"response": "The lease ends on 4 Mar", "done_reason": "length"}
        answer = await _chat(await _started()).chat("When does the lease end?")
        assert answer.message == "The lease ends on 4 Mar"
        assert answer.usage["grounded"] is True
        assert answer.usage["answer_truncated"] is True

    @pytest.mark.asyncio
    async def test_a_complete_reply_is_not_marked_truncated(self, ollama):
        answer = await _chat(await _started()).chat("When does the lease end?")
        assert (answer.message, answer.usage["grounded"]) == ("Yes.", True)
        assert answer.usage["answer_truncated"] is False

    def test_the_api_reports_a_truncated_answer(
        self, client, app, admin_headers, monkeypatch
    ):
        async def generate(_prompt):
            return local_llm_service.LLMReply("The lease ends on 4 Mar", truncated=True)

        monkeypatch.setattr(
            app.state.container.llm_service, "generate_chat_response", generate
        )
        body = client.post(
            "/api/chat", headers=admin_headers, json={"message": "Hi", "use_rag": False}
        ).json()
        assert body["message"] == "The lease ends on 4 Mar"
        assert body["answer_truncated"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("confidence", ["NaN", "Infinity", "true", "7"])
    async def test_a_confidence_that_is_no_number_from_0_to_1_is_dropped(
        self, ollama, confidence
    ):
        """NaN is accepted by json.loads and then breaks every JSON response."""
        ollama.reply = {"response": '{"summary": "ok", "confidence": %s}' % confidence}
        result = await (await _started()).enhance_document_data("Text.", {})
        assert (result["summary"], result["confidence"]) == ("ok", None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("summary", ['["a", "b"]', '{"text": "a"}', "7", "null"])
    async def test_a_summary_that_is_not_text_does_not_fail_the_document(
        self, app, client, ollama, monkeypatch, summary
    ):
        """The document gets the summary it would have without a model."""
        ollama.reply = {"response": '{"summary": %s, "key_points": "a"}' % summary}
        processor = app.state.container.document_processor
        monkeypatch.setattr(processor, "llm_service", await _started())
        result = await processor._enrich(
            "The lease ends on 4 March 2027.", {}, {"enhance_with_ai": True}
        )
        assert result["summary"] == "The lease ends on 4 March 2027."
        assert result["key_points"] == []

    async def test_ollama_must_return_json_for_a_summary_but_not_for_chat(self, ollama):
        """Without it, Llama 3.2 3B leaves out the last brace and nothing parses."""
        llm = await _started()

        await llm.enhance_document_data("The rent is due on Monday.", {})
        assert ollama.sent["format"] == "json"

        await llm.generate_chat_response("When is the rent due?")
        assert "format" not in ollama.sent


class TestAvailabilityFollowsOllama:
    @pytest.mark.asyncio
    async def test_ollama_stopping_is_noticed_without_a_question(self, ollama):
        service = await _started()
        assert service.is_available
        ollama.running = False
        _let_the_next_check_run(service)
        assert await service.check_recovery() is False
        assert "No LLM reachable" in service.degraded_reason
        # The public health page shows the reason. The address may be internal.
        assert service.settings.ollama_base_url not in service.degraded_reason

    @pytest.mark.asyncio
    async def test_ollama_started_after_the_app_is_picked_up(self, ollama):
        ollama.running = False
        service = await _started()
        assert not service.is_available

        ollama.running = True
        _let_the_next_check_run(service)
        assert await service.check_recovery() is True
        assert (await service.generate_chat_response("Hi")).text == "Yes."

    @pytest.mark.asyncio
    async def test_a_question_also_picks_up_a_late_ollama(self, ollama):
        ollama.running = False
        service = await _started()
        with pytest.raises(LLMUnavailableError):
            await service.generate_chat_response("Hi")

        ollama.running = True
        _let_the_next_check_run(service)
        assert (await service.generate_chat_response("Hi")).text == "Yes."

    @pytest.mark.asyncio
    async def test_an_outage_and_back(self, ollama):
        """Up, down, up: seen by the health check and by questions alike."""
        service = await _started()
        for _ in range(2):
            ollama.running = False
            with pytest.raises(LLMUnavailableError):
                await service.generate_chat_response("Hi")
            assert not service.is_available

            ollama.running = True
            _let_the_next_check_run(service)
            assert await service.check_recovery() is True
            assert (await service.generate_chat_response("Hi")).text == "Yes."

        ollama.running = False
        with pytest.raises(LLMUnavailableError):
            await service.generate_chat_response("Hi")
        ollama.running = True
        # A question does not wait for the next check.
        assert (await service.generate_chat_response("Hi")).text == "Yes."
        assert service.is_available

    @pytest.mark.asyncio
    async def test_a_failed_start_leaves_no_open_client(self, ollama):
        """Recovery keeps the first client, and shutdown closes it."""
        ollama.running = False
        service = await _started()
        client = service.client

        ollama.running = True
        _let_the_next_check_run(service)
        assert await service.check_recovery() is True
        assert service.client is client

        await service.close()
        assert client.is_closed
        await service.close()

    @pytest.mark.asyncio
    async def test_starting_without_ollama_logs_one_plain_warning(self, ollama, caplog):
        """Ollama is optional, so its absence is not an error with a traceback."""
        ollama.running = False
        with caplog.at_level("DEBUG", logger="backend.services.local_llm_service"):
            await _started()

        loud = [r for r in caplog.records if r.levelname not in ("DEBUG", "INFO")]
        assert [r.levelname for r in loud] == ["WARNING"]
        assert "No LLM reachable" in loud[0].getMessage()
        assert "searched" in loud[0].getMessage()
        assert not loud[0].exc_info
        assert any(
            r.levelname == "DEBUG" and "Could not list" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_recovery_needs_the_model_not_only_the_server(self, ollama):
        service = await _started()
        ollama.models, ollama.status = [], 404
        with pytest.raises(LLMUnavailableError):
            await service.generate_chat_response("Hi")
        _let_the_next_check_run(service)
        assert await service.check_recovery() is False
        assert f"ollama pull {MODEL}" in service.degraded_reason

        ollama.models = [MODEL]
        _let_the_next_check_run(service)
        assert await service.check_recovery() is True
        assert service.degraded_reason is None

    @pytest.mark.asyncio
    async def test_a_failed_answer_is_not_forgiven_at_once(self, ollama):
        """The server still lists the model, which proves nothing about answers."""
        service = await _started()
        ollama.status = 500
        with pytest.raises(LLMUnavailableError):
            await service.generate_chat_response("Hi")
        assert await service.check_recovery() is False
        assert service.degraded_reason == "Ollama returned HTTP 500"

    @pytest.mark.asyncio
    async def test_an_untagged_model_means_latest(self, ollama, monkeypatch):
        """Ollama lists ``mistral`` as ``mistral:latest``."""
        ollama.models = ["mistral:latest"]
        service = LocalLLMService()
        service.settings = SimpleNamespace(
            ollama_model="mistral", ollama_base_url="http://ollama", ollama_timeout=5
        )
        await service.initialize()
        assert service.is_available
        assert ollama.calls == ["/api/tags"]


class TestPullingTheModel:
    @pytest.mark.asyncio
    async def test_an_error_line_in_the_pull_is_a_failure(self, ollama):
        """Ollama reports a failed pull in the stream, with HTTP 200."""
        ollama.models = []
        ollama.pull = '{"status":"pulling manifest"}\n{"error":"file does not exist"}\n'
        service = await _started()
        assert not service.is_available
        assert f"ollama pull {MODEL}" in service.degraded_reason

    @pytest.mark.asyncio
    async def test_a_successful_pull_makes_the_model_available(self, ollama):
        ollama.models, ollama.pulled_model = [], MODEL
        service = await _started()
        assert service.is_available
        assert ollama.calls == ["/api/tags", "/api/pull", "/api/tags"]

    @pytest.mark.asyncio
    async def test_starting_twice_checks_once(self, ollama):
        """The document processor and chat both start the service they share."""
        ollama.models = []
        service = await _started()
        client, calls = service.client, list(ollama.calls)
        await service.initialize()
        assert service.client is client
        assert ollama.calls == calls


class TestHealthStaysCheap:
    @pytest.mark.asyncio
    async def test_polling_asks_ollama_once_per_interval(self, ollama):
        service = await _started()
        ollama.calls.clear()
        _let_the_next_check_run(service)
        await asyncio.gather(*(service.check_recovery() for _ in range(20)))
        await service.check_recovery()
        assert ollama.calls == ["/api/tags"]

    @pytest.mark.asyncio
    async def test_a_hanging_ollama_does_not_hang_the_check(self, ollama, monkeypatch):
        service = await _started()
        monkeypatch.setattr(service, "PROBE_TIMEOUT_SECONDS", 0.1, raising=False)
        ollama.delay = 30
        _let_the_next_check_run(service)
        began = time.monotonic()
        assert await service.check_recovery() is False
        assert time.monotonic() - began < 5

    def test_the_health_endpoint_reports_the_current_state(
        self, client, app, ollama, monkeypatch
    ):
        service = LocalLLMService()
        client.portal.call(service.initialize)
        monkeypatch.setattr(
            app.state.container.document_processor, "llm_service", service
        )

        def llm_health() -> dict:
            _let_the_next_check_run(service)
            return client.get("/api/health").json()["components"]["llm"]

        assert llm_health()["status"] == "ok"
        ollama.running = False
        assert llm_health()["status"] == "degraded"
        ollama.running, ollama.models = True, []
        stopped = llm_health()
        assert stopped["status"] == "degraded"
        assert f"ollama pull {MODEL}" in stopped["detail"]
        ollama.models = [MODEL]
        assert llm_health()["status"] == "ok"

    def test_probes_never_ask_ollama(self, client, app, ollama, monkeypatch):
        service = LocalLLMService()
        client.portal.call(service.initialize)
        monkeypatch.setattr(
            app.state.container.document_processor, "llm_service", service
        )
        ollama.calls.clear()
        _let_the_next_check_run(service)
        assert client.get("/api/health/live").status_code == 200
        assert client.get("/api/health/ready").status_code == 200
        assert ollama.calls == []
