"""However a request to the language model fails, the app must say so."""

from __future__ import annotations

import httpx
import pytest

from backend.core.config import get_settings
from backend.services import local_llm_service
from backend.services.local_llm_service import LocalLLMService
from backend.utils.exceptions import LLMUnavailableError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("no answer"),
        httpx.RemoteProtocolError("hung up half way"),
        httpx.Response(500, text="out of memory"),
        httpx.Response(200, text="<html>a proxy's page</html>"),
    ],
    ids=["refused", "timeout", "hung-up", "http-500", "not-json"],
)
async def test_the_model_is_reported_unavailable(monkeypatch, failure):
    async def ollama(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            model = get_settings().ollama_model
            return httpx.Response(200, json={"models": [{"name": model}]})
        if isinstance(failure, Exception):
            raise failure
        return failure

    real_client = httpx.AsyncClient
    with monkeypatch.context() as patch:
        patch.setattr(
            local_llm_service.httpx,
            "AsyncClient",
            lambda **options: real_client(
                transport=httpx.MockTransport(ollama), **options
            ),
        )
        service = LocalLLMService()
        await service.initialize()
    assert service.is_available

    with pytest.raises(LLMUnavailableError):
        await service.generate_chat_response("Hi")

    assert not service.is_available
    assert service.degraded_reason
    await service.client.aclose()
