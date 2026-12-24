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
from backend.services.chat_service import ChatService, conversation_key
from backend.services.local_llm_service import LocalLLMService
from backend.services.token_estimate import estimate_tokens
from backend.services.vector_index import SearchResult
from backend.utils.exceptions import AppError, LLMUnavailableError

MODEL = get_settings().ollama_model


class FakeOllama:
    """Answers like Ollama. ``running=False`` refuses the connection."""

    def __init__(self):
        self.running = True
        self.models = [MODEL]
        self.pull = '{"status":"success"}\n'
        self.pulled_model: str | None = None
        self.pull_may_end = asyncio.Event()
        self.pull_may_end.set()
        self.context_length: int | None = None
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
                200,
                json={
                    "models": [
                        {"name": n, "details": {"context_length": self.context_length}}
                        for n in self.models
                    ]
                },
            )
        if request.url.path == "/api/pull":
            await self.pull_may_end.wait()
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
            results=[hit],
            context_results=[hit],
            combined_context=hit.content,
            documents_waiting=0,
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

    async def test_half_a_character_does_not_make_the_reply_unsendable(self, ollama):
        """json.loads accepts half of a surrogate pair, but UTF-8 has none."""
        ollama.reply = {
            "response": r'{"summary": "ok \ud83d", "entities": [{"value": "\ud83d"}]}'
        }
        result = await (await _started()).enhance_document_data("Text.", {})
        assert result["summary"] == "ok ?"
        json.dumps(result, ensure_ascii=False).encode()

    async def test_ollama_must_return_json_for_a_summary_but_not_for_chat(self, ollama):
        """Without it, Llama 3.2 3B leaves out the last brace of some replies."""
        llm = await _started()

        await llm.enhance_document_data("The rent is due on Monday.", {})
        assert ollama.sent["format"] == "json"

        await llm.generate_chat_response("When is the rent due?")
        assert "format" not in ollama.sent


def _table(rows: int) -> str:
    """A pasted table. It takes a token for each 1.7 characters, not for each 4."""
    return "".join(f"| {n:04d} | {n * 37 % 991}.{n % 97:02d} |\n" for n in range(rows))


class TestThePromptFitsTheContextWindow:
    """Ollama cuts a prompt that is too long, starting with the sources."""

    @staticmethod
    async def _ask(ollama, library, message, *, history=(), window=8192, **options):
        """Ask about a library, after a conversation. Returns the service and answer."""
        ollama.context_length = window
        chat = ChatService(
            retrieval_service=library.retrieval, llm_service=await _started()
        )
        chat.is_initialized = True
        key = conversation_key("owner", "s")
        for earlier in history:
            await chat.memory.add_user_message(key, earlier)
            await chat.memory.add_assistant_message(key, f"Noted {earlier[:12]}")
        answer = await chat.chat(message, session_id="s", owner_id="owner", **options)

        # Whatever was sent leaves room for the longest answer.
        assert ollama.sent["options"]["num_ctx"] == window
        assert (
            estimate_tokens(ollama.sent["prompt"]) + ollama.sent["options"]["num_predict"]
            <= window
        )
        return chat, answer

    @pytest.mark.parametrize("window", [2048, 4096, 8192])
    async def test_a_long_conversation_is_cut_and_the_source_is_not(
        self, ollama, open_library, window
    ):
        async with open_library(model="test-model") as library:
            await library.add("doc", "The termination fee is 7777 dollars.")
            _, answer = await self._ask(
                ollama,
                library,
                "What is the termination fee?",
                history=["OLDEST " + _table(400), "OLDER " + _table(400), "Latest."],
                window=window,
            )

        prompt = ollama.sent["prompt"]
        assert "The termination fee is 7777 dollars." in prompt
        assert "User: What is the termination fee?" in prompt
        assert "User: Latest." in prompt
        assert "User: OLD" not in prompt
        assert answer.usage["grounded"] is True
        assert "7777" in answer.sources[0]["content_preview"]

    async def test_a_short_conversation_is_sent_whole(self, ollama, open_library):
        earlier = [f"Question {n}?" for n in range(4)]
        async with open_library(model="test-model") as library:
            await library.add()
            await self._ask(ollama, library, "When does it end?", history=earlier)
        positions = [ollama.sent["prompt"].index(text) for text in earlier]
        assert positions == sorted(positions)

    async def test_the_weakest_sources_are_left_out_and_not_cited(
        self, ollama, open_library
    ):
        async with open_library(model="test-model") as library:
            for n in range(5):
                await library.add(f"doc{n}", "fee " * (50 - 5 * n) + "clause " * 150)
            _, wide = await self._ask(ollama, library, "fee", window=8192)
            _, narrow = await self._ask(ollama, library, "fee", window=2048)

        def cited(answer):
            return [source["document_id"] for source in answer.sources]

        assert 0 < len(cited(narrow)) < len(cited(wide))
        assert cited(narrow) == cited(wide)[: len(cited(narrow))]
        sent = ollama.sent["prompt"].count("[Source ")
        assert sent == len(cited(narrow))

    async def test_a_question_that_leaves_no_room_is_refused(self, ollama, open_library):
        async with open_library(model="test-model") as library:
            chat, _ = await self._ask(ollama, library, "Short?")
            before = await chat.get_session_history("s", "owner")
            with pytest.raises(AppError) as refused:
                await chat.chat("1 2 3 4 " * 1250, session_id="s", owner_id="owner")
            assert refused.value.status_code == 422
            assert "too long" in refused.value.message
            assert await chat.get_session_history("s", "owner") == before

    @pytest.mark.parametrize("window", [2048, 8192])
    async def test_the_analysis_of_a_document_fits_too(self, ollama, window):
        ollama.context_length = window
        letters = "\N{CYRILLIC SMALL LETTER ZHE}" * 9 + " "
        await (await _started()).enhance_document_data(
            letters * 400, {"filename": "report " * 30}
        )
        sent = ollama.sent
        assert letters * 10 in sent["prompt"]
        assert estimate_tokens(sent["prompt"]) + sent["options"]["num_predict"] <= window

    async def test_a_model_with_a_shorter_limit_uses_its_own(self, ollama):
        ollama.context_length = 2048
        assert (await _started()).context_window == 2048
        ollama.context_length = 131072
        assert (await _started()).context_window == get_settings().ollama_num_ctx
        ollama.context_length = None  # an Ollama that does not say
        assert (await _started()).context_window == get_settings().ollama_num_ctx

    @pytest.mark.parametrize(
        ("status", "reply"),
        [
            (400, {"error": "request (2432 tokens) exceeds the available context size"}),
            (200, {"response": "I have no access to that.", "prompt_eval_count": 9}),
        ],
        ids=["refused", "cut by an older Ollama"],
    )
    async def test_a_prompt_that_was_not_read_whole_gives_no_answer(
        self, ollama, status, reply, caplog
    ):
        service = await _started()
        ollama.status, ollama.reply = status, reply
        answer = await _chat(service).chat("When does the lease end?")

        assert ollama.sent["truncate"] is False
        assert answer.usage["grounded"] is False
        assert "too long for the language model" in answer.message
        assert "no access" not in answer.message
        assert "does not fit in the model's context window" in caplog.text
        assert service.is_available, "the model works, only not with this prompt"

    async def test_a_prompt_read_whole_is_answered(self, ollama):
        ollama.reply = {"response": "Yes.", "prompt_eval_count": 120}
        answer = await _chat(await _started()).chat("When does the lease end?")
        assert (answer.message, answer.usage["grounded"]) == ("Yes.", True)

    @pytest.mark.parametrize(
        ("text", "tokens"),
        [
            ("The tenant shall pay the monthly rent of nine hundred dollars. ", 12),
            ("| 0001 | 37.01 | 13 |\n", 13),
            ("1,2,3,4,5,6,7,8,9,0,", 20),
            ("Die Kündigungsgebühr des Mietvertrages beträgt siebzig Euro. ", 21),
            ("किराया अनुबंध की समाप्ति शुल्क सात हजार रुपये है। ", 25),
            ("本合同的终止费用为七千七百七十七元。", 15),
            ("ஒப்பந்தத்தின் முடிவுக் கட்டணம் ஏழாயிரத்து ", 54),
            ("🌍🍕🎉🏠", 12),
        ],
        ids="english table digits german hindi chinese tamil emoji".split(),
    )
    def test_the_estimate_is_not_below_the_real_count(self, text, tokens):
        """``tokens`` is what llama3.2:3b counts for one repetition of the text."""
        assert tokens * 100 <= estimate_tokens(text * 100) <= tokens * 300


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
        await service._pull_task
        assert not service.is_available
        assert f"ollama pull {MODEL}" in service.degraded_reason

    @pytest.mark.asyncio
    async def test_the_start_does_not_wait_for_the_pull(self, ollama):
        """It can take minutes, and nothing answers until the start is over."""
        ollama.models, ollama.pulled_model = [], MODEL
        ollama.pull_may_end.clear()
        service = await asyncio.wait_for(_started(), 5)

        for _ in range(2):
            assert await service.check_recovery() is False
            assert "is downloading the model" in service.degraded_reason
            _let_the_next_check_run(service)
        with pytest.raises(LLMUnavailableError, match="still being downloaded"):
            await service.generate_chat_response("Hi")

        ollama.pull_may_end.set()
        await service._pull_task
        assert service.is_available
        assert (await service.generate_chat_response("Hi")).text == "Yes."
        assert ollama.calls.count("/api/pull") == 1

    @pytest.mark.asyncio
    async def test_closing_ends_a_running_pull(self, ollama):
        ollama.models = []
        ollama.pull_may_end.clear()
        service = await _started()
        pull = service._pull_task
        await asyncio.sleep(0)

        await asyncio.wait_for(service.close(), 5)
        assert pull.cancelled()

    def test_health_says_that_the_model_is_being_downloaded(
        self, client, app, ollama, monkeypatch
    ):
        ollama.models, ollama.pulled_model = [], MODEL
        client.portal.call(ollama.pull_may_end.clear)
        service = LocalLLMService()
        client.portal.call(service.initialize)
        monkeypatch.setattr(
            app.state.container.document_processor, "llm_service", service
        )

        def llm_health() -> dict:
            return client.get("/api/health").json()["components"]["llm"]

        assert llm_health()["status"] == "starting"
        assert f"downloading the model {MODEL}" in llm_health()["detail"]
        assert client.get("/api/health/ready").status_code == 200

        async def finish():
            ollama.pull_may_end.set()
            await service._pull_task

        client.portal.call(finish)
        assert llm_health()["status"] == "ok"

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
