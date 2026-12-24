"""Document updates over a real WebSocket.

These use the real route, pipeline and manager, and read what a connected
client actually receives.
"""

from __future__ import annotations

import io
import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from fastapi import UploadFile
from starlette.websockets import WebSocketDisconnect

from backend.api.routers import documents
from backend.repositories.document_repository import ANY_OWNER
from backend.services import websocket_manager
from backend.services.websocket_manager import WebSocketManager

SOCKET = "/api/documents/ws/any-label"
POLICY_VIOLATION = 1008


@pytest.fixture
def container(client):
    """The services behind the running application."""
    return client.app.state.container


@pytest.fixture
def queued_document(client, container, auth_headers):
    """Accept uploads for the demo user through the real service, unprocessed."""
    owner_id = client.get("/api/auth/me", headers=auth_headers).json()["user_id"]
    created: List[str] = []

    def create():
        async def accept():
            return await container.document_processor.accept_upload(
                file=UploadFile(
                    file=io.BytesIO(b"The renewal date is 31 March 2026."),
                    filename="terms.txt",
                ),
                owner_id=owner_id,
                processing_options={"enhance_with_ai": False},
            )

        document_id, stored = client.portal.call(accept)
        created.append(document_id)
        return document_id, owner_id, stored.path

    yield create

    for document_id in created:
        client.delete(f"/api/documents/{document_id}", headers=auth_headers)


@pytest.fixture
def process(client, container):
    """Run the pipeline the way the upload route schedules it."""

    def run(document_id: str, owner_id: str, path: str) -> None:
        client.portal.call(
            documents._process_document_task,
            container.document_processor,
            container.websocket_manager,
            document_id,
            owner_id,
            path,
            {"enhance_with_ai": False},
            "terms.txt",
        )

    return run


def _drain(socket) -> List[Dict[str, Any]]:
    """Every frame sent so far. A ping marks the end, so nothing can hang."""
    socket.send_json({"type": "ping"})
    frames = []
    while (frame := socket.receive_json())["type"] != "pong":
        frames.append(frame)
    return frames


def _subscribe(socket, document_id: Any) -> List[Dict[str, Any]]:
    """Ask for a document's updates and return the replies."""
    socket.send_json({"type": "subscribe", "document_id": document_id})
    return _drain(socket)


def _comparable(frame: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in frame.items() if k not in ("document_id", "timestamp")}


class TestSignIn:
    """The socket follows the same rule as the HTTP routes: a valid token."""

    def test_a_token_in_the_authorization_header_connects(self, client, auth_headers):
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            assert socket.receive_json()["status"] == "connected"

    def test_a_token_in_the_first_message_connects(self, client, auth_token):
        """Browsers cannot set a header on a WebSocket."""
        with client.websocket_connect(SOCKET) as socket:
            socket.send_json({"type": "auth", "token": auth_token})
            assert socket.receive_json()["status"] == "connected"

    @pytest.mark.parametrize("value", ["Bearer not-a-token", "Bearer "])
    def test_an_invalid_header_token_is_refused(self, client, value, monkeypatch):
        monkeypatch.setattr(documents, "WEBSOCKET_AUTH_SECONDS", 0.05)
        with client.websocket_connect(SOCKET, headers={"Authorization": value}) as socket:
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == POLICY_VIOLATION

    @pytest.mark.parametrize(
        "message",
        [
            {"type": "auth", "token": "not-a-token"},
            {"type": "auth", "token": 7},
            {"type": "auth"},
            {"type": "subscribe", "document_id": "doc-1"},
            ["auth"],
        ],
    )
    def test_a_first_message_without_a_valid_token_is_refused(self, client, message):
        with client.websocket_connect(SOCKET) as socket:
            socket.send_json(message)
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == POLICY_VIOLATION

    def test_a_client_that_never_signs_in_is_disconnected(
        self, client, container, monkeypatch
    ):
        monkeypatch.setattr(documents, "WEBSOCKET_AUTH_SECONDS", 0.05)
        before = container.websocket_manager.active_connection_count
        with client.websocket_connect(SOCKET) as socket:
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == POLICY_VIOLATION
        assert container.websocket_manager.active_connection_count == before

    def test_the_token_is_never_logged(self, client, auth_token, caplog):
        caplog.set_level(logging.DEBUG)
        with client.websocket_connect(SOCKET) as socket:
            socket.send_json({"type": "auth", "token": auth_token})
            assert socket.receive_json()["status"] == "connected"
            # Sent a second time, and once in a message that does not parse.
            socket.send_json({"type": "auth", "token": auth_token})
            socket.send_text('{"type": "auth", "token": "' + auth_token)
            _drain(socket)
        assert caplog.records
        assert auth_token not in caplog.text

    def test_no_token_is_needed_when_authentication_is_off(self, client, monkeypatch):
        """The HTTP routes serve one local user then, and so does the socket."""
        settings = documents.get_settings()
        monkeypatch.setattr(settings, "require_authentication", False)
        with client.websocket_connect(SOCKET) as socket:
            assert socket.receive_json()["status"] == "connected"

    def test_the_connection_ends_when_the_token_does(self, client, container):
        token = container.auth_service.create_access_token(
            {"sub": "demo", "username": "demo"}, expires_delta=timedelta(seconds=3)
        )
        with client.websocket_connect(
            SOCKET, headers={"Authorization": f"Bearer {token}"}
        ) as socket:
            assert socket.receive_json()["status"] == "connected"
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == POLICY_VIOLATION
        assert "expired" in closed.value.reason

    def test_only_an_allowed_browser_origin_connects(self, client, auth_headers):
        allowed = documents.get_settings().allowed_origins[0]
        with client.websocket_connect(
            SOCKET, headers={**auth_headers, "Origin": allowed}
        ) as socket:
            assert socket.receive_json()["status"] == "connected"

        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(
                SOCKET, headers={**auth_headers, "Origin": "https://other.example"}
            ):
                pass
        assert closed.value.code == POLICY_VIOLATION


class TestOwnership:
    def test_other_owners_and_unknown_documents_get_the_same_reply(
        self, client, container, admin_headers, queued_document
    ):
        document_id, _, _ = queued_document()

        with client.websocket_connect(SOCKET, headers=admin_headers) as socket:
            socket.receive_json()
            (someone_elses,) = _subscribe(socket, document_id)
            (unknown,) = _subscribe(socket, str(uuid.uuid4()))
            client.portal.call(
                container.websocket_manager.broadcast_status, document_id, "completed"
            )
            after_broadcast = _drain(socket)

        assert someone_elses["error_code"] == "not_found"
        assert _comparable(someone_elses) == _comparable(unknown)
        assert after_broadcast == []

    @pytest.mark.parametrize(
        "document_id", [None, 7, ["doc"], {"id": "doc"}, "a\0b", "\ud800"]
    )
    def test_a_value_that_is_no_document_id_is_not_found(
        self, client, auth_headers, container, monkeypatch, document_id
    ):
        """A database refuses some of them with an error."""
        find = AsyncMock()
        monkeypatch.setattr(container.document_repository, "get", find)
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            (reply,) = _subscribe(socket, document_id)
        assert reply["error_code"] == "not_found"
        find.assert_not_awaited()

    def test_two_clients_with_the_same_client_id_both_get_updates(
        self, client, auth_headers, queued_document, process
    ):
        document_id, owner_id, path = queued_document()

        with (
            client.websocket_connect(SOCKET, headers=auth_headers) as first,
            client.websocket_connect(SOCKET, headers=auth_headers) as second,
        ):
            ids = [socket.receive_json()["client_id"] for socket in (first, second)]
            for socket in (first, second):
                assert _subscribe(socket, document_id)[0]["type"] == "subscribed"
            process(document_id, owner_id, path)
            received = [_drain(socket) for socket in (first, second)]

        assert ids[0] != ids[1]
        for frames in received:
            assert frames[-1]["status"] == "completed"

    def test_another_user_with_the_same_client_id_leaves_the_connection_alone(
        self, client, auth_headers, admin_headers, queued_document, process
    ):
        document_id, owner_id, path = queued_document()

        with (
            client.websocket_connect(SOCKET, headers=auth_headers) as owner,
            client.websocket_connect(SOCKET, headers=admin_headers) as other,
        ):
            for socket in (owner, other):
                socket.receive_json()
            assert _subscribe(owner, document_id)[0]["type"] == "subscribed"
            assert _subscribe(other, document_id)[0]["error_code"] == "not_found"
            process(document_id, owner_id, path)
            assert _drain(owner)[-1]["status"] == "completed"
            assert _drain(other) == []


class TestLimits:
    def test_an_address_holds_a_limited_number_of_connections(
        self, client, auth_headers, monkeypatch
    ):
        monkeypatch.setattr(websocket_manager, "MAX_CONNECTIONS_PER_ADDRESS", 1)
        # Not signed in yet, and counted all the same.
        with client.websocket_connect(SOCKET):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(SOCKET, headers=auth_headers):
                    pass
        # Leaving makes room again.
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            assert socket.receive_json()["status"] == "connected"

    def test_a_connection_follows_a_limited_number_of_documents(
        self, client, auth_headers, queued_document, monkeypatch
    ):
        monkeypatch.setattr(websocket_manager, "MAX_SUBSCRIPTIONS", 1)
        first, second = queued_document()[0], queued_document()[0]
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            assert _subscribe(socket, first)[0]["type"] == "subscribed"
            (reply,) = _subscribe(socket, second)
        assert reply["error_code"] == "too_many_subscriptions"

    def test_a_long_message_closes_the_connection(self, client, auth_headers):
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            socket.send_text("x" * (documents.MAX_WEBSOCKET_MESSAGE + 1))
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == 1009

    def test_a_binary_message_closes_the_connection(self, client, auth_headers):
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            socket.send_bytes(b"\x00")
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
        assert closed.value.code == 1003

    @pytest.mark.parametrize("text", ["not json", "[]", "7", "[" * 8000])
    def test_an_unreadable_message_is_answered_and_the_connection_stays(
        self, client, auth_headers, text
    ):
        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            socket.send_text(text)
            (reply,) = _drain(socket)
        assert reply["error_code"] == "invalid_message"


class TestTerminalStatusReachesSubscribers:
    def test_completed_document_sends_its_status_with_iso_timestamps(
        self, client, auth_headers, queued_document, process
    ):
        document_id, owner_id, path = queued_document()

        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            assert [f["type"] for f in _subscribe(socket, document_id)] == ["subscribed"]
            process(document_id, owner_id, path)
            frames = _drain(socket)

        assert [f["progress"] for f in frames if f["type"] == "progress"][-1] == 100
        assert frames[-1]["type"] == "status"
        assert [f["status"] for f in frames if f["type"] == "status"] == ["completed"]

        data = frames[-1]["data"]
        assert datetime.fromisoformat(data["created_at"]) <= datetime.fromisoformat(
            data["completed_at"]
        )
        # The socket and the status endpoint must describe a document alike.
        status = client.get(
            f"/api/documents/{document_id}/status", headers=auth_headers
        ).json()
        assert data == {key: status[key] for key in data}

    def test_failed_document_sends_its_status_and_reason(
        self, client, auth_headers, queued_document, process
    ):
        document_id, owner_id, path = queued_document()

        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            _subscribe(socket, document_id)
            # The stored upload is gone by the time processing starts.
            process(document_id, owner_id, path + ".missing")
            frames = _drain(socket)

        assert [f["status"] for f in frames if f["type"] == "status"] == ["failed"]
        assert frames[-1]["data"]["error"]
        datetime.fromisoformat(frames[-1]["data"]["created_at"])

    def test_subscribing_after_the_end_sends_the_final_status(
        self, client, auth_headers, queued_document, process
    ):
        """A small file can finish before its uploader has subscribed."""
        document_id, owner_id, path = queued_document()
        process(document_id, owner_id, path)

        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            subscribed, final = _subscribe(socket, document_id)

        assert subscribed["type"] == "subscribed"
        assert (final["type"], final["status"]) == ("status", "completed")
        assert final["data"]["document_id"] == document_id

    def test_broadcast_status_accepts_a_real_document_payload(
        self, client, container, auth_headers, queued_document
    ):
        document_id, _, _ = queued_document()

        async def broadcast():
            document = await container.document_repository.get(
                document_id, owner_id=ANY_OWNER
            )
            payload = document.to_status_dict()
            await container.websocket_manager.broadcast_status(
                document_id, "completed", data=payload
            )
            return payload

        with client.websocket_connect(SOCKET, headers=auth_headers) as socket:
            socket.receive_json()
            _subscribe(socket, document_id)
            payload = client.portal.call(broadcast)
            (frame,) = _drain(socket)

        assert frame["status"] == "completed"
        assert (
            datetime.fromisoformat(frame["data"]["created_at"]) == payload["created_at"]
        )


class _Socket:
    """A connection whose sends can fail, which a healthy client never shows."""

    def __init__(self, on_send=None):
        self.sent: List[Dict[str, Any]] = []
        self.on_send = on_send

    async def send_json(self, message: Dict[str, Any]) -> None:
        json.dumps(message)  # what the real one does first
        if self.on_send is not None:
            await self.on_send(message)
        self.sent.append(message)


async def _follow(manager: WebSocketManager, socket: _Socket, document_id: str) -> str:
    async def find_document(_):
        return {"status": "processing"}

    connection_id = await manager.connect(socket, find_document)
    await manager.handle_client_message(
        connection_id, json.dumps({"type": "subscribe", "document_id": document_id})
    )
    return connection_id


class TestBroadcast:
    @pytest.mark.asyncio
    async def test_every_message_type_is_sent(self):
        manager, socket = WebSocketManager(), _Socket()
        await _follow(manager, socket, "doc-1")
        await manager.broadcast_progress("doc-1", 40, stage="Extracting text")
        await manager.broadcast_status("doc-1", "queued", {"created_at": datetime.now()})
        await manager.broadcast_status("doc-2", "failed")  # not followed

        connection, subscribed, progress, status = socket.sent
        assert connection["type"] == "connection"
        assert subscribed["type"] == "subscribed"
        assert (progress["type"], progress["progress"]) == ("progress", 40)
        datetime.fromisoformat(status["data"]["created_at"])

    @pytest.mark.asyncio
    async def test_a_failed_send_is_logged_and_others_still_get_the_message(self, caplog):
        async def closed(message):
            if message["type"] == "status":
                raise RuntimeError("connection is closed")

        manager, healthy = WebSocketManager(), _Socket()
        gone = await _follow(manager, _Socket(closed), "doc-1")
        await _follow(manager, healthy, "doc-1")

        with caplog.at_level(logging.WARNING):
            await manager.broadcast_status("doc-1", "completed")

        assert healthy.sent[-1]["status"] == "completed"
        (record,) = [r for r in caplog.records if r.levelno >= logging.WARNING]
        for expected in ("status", "doc-1", gone, "RuntimeError: connection is closed"):
            assert expected in record.getMessage()

    @pytest.mark.asyncio
    async def test_a_client_leaving_during_a_broadcast_does_not_skip_the_next(self):
        manager, stayer = WebSocketManager(), _Socket()

        async def leave(message):
            if message["type"] == "status":
                await manager.disconnect(leaver)

        leaver = await _follow(manager, _Socket(leave), "doc-1")
        await _follow(manager, stayer, "doc-1")

        await manager.broadcast_status("doc-1", "completed")

        assert stayer.sent[-1]["status"] == "completed"
        assert manager.active_connection_count == 1
