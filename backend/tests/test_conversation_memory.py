"""Conversation history belongs to the person who had the conversation.

Session ids are chosen by the client and are easy to repeat: the document
viewer uses ``doc-<document_id>``. Two people using the same id must each get
their own history.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from backend.core.config import get_settings


@pytest.fixture
def prompts(app, client, monkeypatch) -> list[str]:
    """Answer every question with "Noted." and record the prompts sent."""
    sent: list[str] = []

    async def generate(prompt: str) -> str:
        sent.append(prompt)
        return "Noted."

    monkeypatch.setattr(
        app.state.container.llm_service, "generate_chat_response", generate
    )
    return sent


def _ask(client, headers, session_id, message, **extra):
    response = client.post(
        "/api/chat",
        headers=headers,
        json={"message": message, "session_id": session_id, "use_rag": False, **extra},
    )
    assert response.status_code == 200, response.text
    assert response.json()["session_id"] == session_id
    return response.json()


def _history(client, headers, session_id) -> list[str]:
    body = client.get(f"/api/memory/{session_id}", headers=headers).json()
    assert body["session_id"] == session_id
    assert body["message_count"] == len(body["messages"])
    return [m["content"] for m in body["messages"]]


class TestEachUserHasTheirOwnConversation:
    def test_reading(self, client, auth_headers, admin_headers, prompts):
        session = f"doc-{uuid4()}"
        _ask(client, auth_headers, session, "The rent is 900.")

        assert _history(client, admin_headers, session) == []
        assert _history(client, auth_headers, session) == ["The rent is 900.", "Noted."]

    def test_clearing(self, client, auth_headers, admin_headers, prompts):
        session = f"doc-{uuid4()}"
        _ask(client, auth_headers, session, "The rent is 900.")

        response = client.delete(f"/api/memory/{session}", headers=admin_headers)
        assert response.status_code == 200
        assert response.json() == {"session_id": session, "cleared": False}
        assert len(_history(client, auth_headers, session)) == 2

        response = client.delete(f"/api/memory/{session}", headers=auth_headers)
        assert response.json() == {"session_id": session, "cleared": True}
        assert _history(client, auth_headers, session) == []

    def test_asking(self, client, auth_headers, admin_headers, prompts):
        """Neither side's turns reach the other's prompt or history."""
        session = f"doc-{uuid4()}"
        _ask(client, auth_headers, session, "The rent is 900.")
        _ask(client, admin_headers, session, "Which figure did I mention?")
        assert "900" not in prompts[-1]

        _ask(client, auth_headers, session, "And the deposit?")
        assert "The rent is 900." in prompts[-1]
        assert "Which figure" not in prompts[-1]
        assert _history(client, admin_headers, session) == [
            "Which figure did I mention?",
            "Noted.",
        ]

    def test_trimming(self, client, auth_headers, admin_headers, prompts):
        """Regenerating an answer trims history, but only the caller's own."""
        session = f"doc-{uuid4()}"
        _ask(client, auth_headers, session, "The rent is 900.")
        _ask(client, admin_headers, session, "Hello.", truncate_history_to=0)
        assert _history(client, auth_headers, session) == ["The rent is 900.", "Noted."]

    def test_with_authentication_disabled(self, client, prompts, monkeypatch):
        monkeypatch.setattr(get_settings(), "require_authentication", False)
        session = f"doc-{uuid4()}"
        _ask(client, {}, session, "The rent is 900.")
        assert _history(client, {}, session) == ["The rent is 900.", "Noted."]
        assert client.delete(f"/api/memory/{session}").json()["cleared"] is True
        assert _history(client, {}, session) == []

    @pytest.mark.asyncio
    async def test_one_user_does_not_wait_for_another(self):
        """A slow answer holds up its own conversation, nobody else's."""
        from types import SimpleNamespace

        from backend.services.chat_service import ChatService

        started, release = asyncio.Event(), asyncio.Event()

        async def generate(prompt):
            if "Slow" in prompt:
                started.set()
                await release.wait()
            return "Done."

        service = ChatService(
            retrieval_service=SimpleNamespace(embeddings_are_real=True),
            llm_service=SimpleNamespace(
                settings=SimpleNamespace(ollama_model="m"),
                generate_chat_response=generate,
            ),
        )
        service.is_initialized = True
        slow = asyncio.create_task(
            service.chat("Slow", session_id="s", owner_id="ann", use_rag=False)
        )
        await started.wait()
        try:
            await asyncio.wait_for(
                service.chat("Quick", session_id="s", owner_id="bob", use_rag=False), 2
            )
        finally:
            release.set()
            await slow

    def test_ids_that_look_alike_stay_apart(self):
        """An owner and a session id cannot be split in two different ways."""
        from backend.services.chat_service import conversation_key

        keys = {
            conversation_key("ann", "b:c"),
            conversation_key("ann:b", "c"),
            conversation_key("ann", '", "b'),
            conversation_key(None, "ann"),
            conversation_key("None", "ann"),
        }
        assert len(keys) == 5
