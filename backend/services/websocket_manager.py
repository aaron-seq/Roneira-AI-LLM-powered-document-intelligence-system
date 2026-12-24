"""WebSocket connection manager for real-time updates.

Sends document progress and status changes to the clients that asked for them.
A client can only ask for documents its user owns.
"""

import json
import logging
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Iterator, Optional, Set

from fastapi import WebSocket
from fastapi.encoders import jsonable_encoder

logger = logging.getLogger(__name__)

#: Looks a document up for the connected user: its status, or ``None`` when it
#: does not exist or is not theirs.
DocumentLookup = Callable[[str], Awaitable[Optional[Dict[str, Any]]]]

#: Subscriptions one connection may hold.
MAX_SUBSCRIPTIONS = 100

#: Connections open from one address, signed in or not.
MAX_CONNECTIONS_PER_ADDRESS = 50


@dataclass
class _Connection:
    """One accepted WebSocket and the documents it follows."""

    websocket: WebSocket
    find_document: DocumentLookup
    #: Chosen here, never by the client, so no client can take over another's.
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    documents: Set[str] = field(default_factory=set)


class WebSocketManager:
    """Manages WebSocket connections for real-time client updates."""

    def __init__(self):
        self._connections: Dict[str, _Connection] = {}
        self._per_address: Counter[str] = Counter()

    @contextmanager
    def admit(self, address: str) -> Iterator[bool]:
        """Count a connection while it is open, or say that there are too many."""
        if self._per_address[address] >= MAX_CONNECTIONS_PER_ADDRESS:
            logger.warning("Too many WebSocket connections from %s", address)
            yield False
            return
        self._per_address[address] += 1
        try:
            yield True
        finally:
            self._per_address[address] -= 1
            if not self._per_address[address]:
                del self._per_address[address]

    async def connect(self, websocket: WebSocket, find_document: DocumentLookup) -> str:
        """Register an accepted connection.

        Args:
            websocket: The WebSocket connection, already accepted.
            find_document: Looks up a document this client's user may follow.

        Returns:
            The connection's id, which every later call takes.
        """
        connection = _Connection(websocket, find_document)
        self._connections[connection.id] = connection
        logger.info("WebSocket connected: %s", connection.id)

        await self._send(
            connection,
            {
                "type": "connection",
                "status": "connected",
                "client_id": connection.id,
                "timestamp": datetime.utcnow().isoformat(),
            },
        )
        return connection.id

    async def disconnect(self, connection_id: str) -> None:
        """Forget a connection and its subscriptions."""
        if self._connections.pop(connection_id, None) is not None:
            logger.info("WebSocket disconnected: %s", connection_id)

    async def broadcast_progress(
        self, document_id: str, progress: int, stage: Optional[str] = None
    ) -> None:
        """Broadcast processing progress to subscribed clients.

        Args:
            document_id: Document being processed.
            progress: Progress percentage (0-100).
            stage: Optional processing stage description.
        """
        message = {
            "type": "progress",
            "document_id": document_id,
            "progress": progress,
            "stage": stage,
            "timestamp": datetime.utcnow().isoformat(),
        }

        await self._broadcast_to_document_subscribers(document_id, message)

    async def broadcast_status(
        self, document_id: str, status: str, data: Optional[Dict[str, Any]] = None
    ) -> None:
        """Broadcast status update to subscribed clients.

        Args:
            document_id: Document identifier.
            status: New status value.
            data: Optional additional data to include.
        """
        await self._broadcast_to_document_subscribers(
            document_id, self._status_message(document_id, status, data)
        )

    async def handle_client_message(self, connection_id: str, message: str) -> None:
        """Handle incoming message from a client.

        Args:
            connection_id: Connection that sent the message.
            message: Raw message string. Never logged: it can hold a token.
        """
        connection = self._connections.get(connection_id)
        if connection is None:
            return

        try:
            data = json.loads(message)
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict):
            logger.debug("WebSocket %s sent something other than JSON", connection_id)
            await self._send(
                connection,
                self._error_message(None, "Send a JSON object.", "invalid_message"),
            )
            return

        if data.get("type") == "subscribe":
            await self._subscribe(connection, data.get("document_id"))
        elif data.get("type") == "ping":
            await self._send(
                connection,
                {"type": "pong", "timestamp": datetime.utcnow().isoformat()},
            )
        else:
            logger.debug("WebSocket %s sent an unknown message type", connection_id)

    async def _subscribe(self, connection: _Connection, document_id: Any) -> None:
        """Follow a document, if it is one of the user's own."""
        # The database refuses a NUL character or half a surrogate pair, and the
        # reply could not carry it either.
        if not (
            isinstance(document_id, str)
            and document_id.isascii()
            and document_id.isprintable()
        ):
            document_id = None

        if len(connection.documents) >= MAX_SUBSCRIPTIONS:
            await self._send(
                connection,
                self._error_message(
                    document_id,
                    f"This connection already follows {MAX_SUBSCRIPTIONS} documents.",
                    "too_many_subscriptions",
                ),
            )
            return

        if document_id is None or await connection.find_document(document_id) is None:
            # One reply for "no such document" and "someone else's", as the
            # HTTP routes do: a different one would confirm that it exists.
            await self._send(
                connection,
                self._error_message(document_id, "Document not found", "not_found"),
            )
            return

        connection.documents.add(document_id)
        await self._send(connection, {"type": "subscribed", "document_id": document_id})

        # Looked up again now that updates reach this client. A document that is
        # already finished has sent its last one, so nothing else would tell it.
        current = await connection.find_document(document_id)
        if current is not None and current["status"] in ("completed", "failed"):
            await self._send(
                connection, self._status_message(document_id, current["status"], current)
            )

    @staticmethod
    def _status_message(
        document_id: str, status: str, data: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        return {
            "type": "status",
            "document_id": document_id,
            "status": status,
            "data": data,
            "timestamp": datetime.utcnow().isoformat(),
        }

    @staticmethod
    def _error_message(
        document_id: Any, error: str, error_code: Optional[str]
    ) -> Dict[str, Any]:
        return {
            "type": "error",
            "document_id": document_id,
            "error": error,
            "error_code": error_code,
            "timestamp": datetime.utcnow().isoformat(),
        }

    async def _broadcast_to_document_subscribers(
        self, document_id: str, message: Dict[str, Any]
    ) -> None:
        """Send message to all clients subscribed to a document.

        Args:
            document_id: Document identifier.
            message: Message to broadcast.
        """
        # A list, because clients come and go while the sends are awaited.
        subscribers = [
            connection
            for connection in self._connections.values()
            if document_id in connection.documents
        ]
        for connection in subscribers:
            await self._send(connection, message)

    async def _send(self, connection: _Connection, message: Dict[str, Any]) -> None:
        """Send one message. A failure is logged, and stops nobody else's."""
        try:
            # Encoded as the HTTP routes encode: a document's status holds
            # datetimes, which plain JSON refuses.
            await connection.websocket.send_json(jsonable_encoder(message))
        except Exception as exc:
            logger.warning(
                "Could not send WebSocket %s message for document %s to %s: %s: %s",
                message["type"],
                message.get("document_id"),
                connection.id,
                type(exc).__name__,
                exc,
            )

    @property
    def active_connection_count(self) -> int:
        """Get the number of active connections."""
        return len(self._connections)
