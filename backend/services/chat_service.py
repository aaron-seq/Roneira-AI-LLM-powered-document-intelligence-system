"""
Chat Service for RAG-Powered Conversations

Provides chat completion functionality with RAG integration
and conversation management.
"""

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from weakref import WeakValueDictionary

from backend.services.local_llm_service import LLMReply, LocalLLMService
from backend.services.memory_service import MemoryService
from backend.services.prompt_service import PromptService
from backend.services.retrieval_service import RetrievalContext, RetrievalService
from backend.services.token_estimate import estimate_tokens
from backend.utils.exceptions import AppError, LLMUnavailableError

logger = logging.getLogger(__name__)

#: The most tokens of earlier messages sent with a question. More would fit, but
#: without a graphics card the model may read only 25 tokens a second, and
#: OLLAMA_TIMEOUT is 120 seconds.
HISTORY_TOKENS = 2000

#: A question must leave this many tokens for the passages that answer it.
MIN_CONTEXT_TOKENS = 500

#: What the prompt adds to each message: who wrote it, and a blank line.
LABEL_TOKENS = 10


def conversation_key(owner_id: Optional[str], session_id: str) -> str:
    """Name one user's conversation in memory.

    The client picks the session id, so it names a conversation only together
    with its owner. JSON keeps the two apart whatever characters they contain.
    """
    return json.dumps([owner_id, session_id])


def _narrowed(allowed: Optional[List[str]], wanted: Optional[str]) -> Optional[List[str]]:
    """The documents to search: only ``wanted``, and only if it is allowed."""
    if not wanted:
        return allowed
    return [wanted] if allowed is None or wanted in allowed else []


def _latest(messages: List[Dict[str, str]], max_tokens: int) -> List[Dict[str, str]]:
    """The last messages that fit in ``max_tokens`` together."""
    first = len(messages)
    while first:
        max_tokens -= estimate_tokens(messages[first - 1]["content"]) + LABEL_TOKENS
        if max_tokens < 0:
            break
        first -= 1
    return messages[first:]


@dataclass
class ChatResponse:
    """Response from a chat completion."""

    message: str
    session_id: str
    sources: List[Dict[str, Any]]
    model: str
    usage: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message": self.message,
            "session_id": self.session_id,
            "sources": self.sources,
            "model": self.model,
            "usage": self.usage,
        }


class ChatService:
    """
    Main service for RAG-powered chat completions.

    Integrates retrieval, memory, prompts, and LLM for
    context-aware conversations.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        memory_service: Optional[MemoryService] = None,
        prompt_service: Optional[PromptService] = None,
        llm_service: Optional[LocalLLMService] = None,
    ):
        # Injected, not constructed here, so uploads, search and chat share one
        # embedding model and the vectors held in memory.
        self.retrieval = retrieval_service
        self.memory = memory_service or MemoryService()
        self.prompts = prompt_service or PromptService()
        self.llm = llm_service or LocalLLMService()

        self.is_initialized = False
        #: One turn at a time per session. An entry goes when its last user does.
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )

    async def initialize(self) -> None:
        """Initialize all component services."""
        if self.is_initialized:
            return
        await self.llm.initialize()
        self.is_initialized = True
        logger.info("ChatService initialized successfully")

    async def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
        use_rag: bool = True,
        rag_top_k: int = 5,
        document_filter: Optional[str] = None,
        owner_id: Optional[str] = None,
        allowed_document_ids: Optional[List[str]] = None,
        truncate_history_to: Optional[int] = None,
    ) -> ChatResponse:
        """
        Process a chat message with optional RAG.

        Args:
            message: User message
            session_id: Conversation session ID, unique per owner
            use_rag: Whether to use retrieval augmentation
            rag_top_k: Number of chunks to retrieve
            document_filter: Restrict retrieval to a single document
            owner_id: The user asking; scopes both history and retrieval
            allowed_document_ids: Explicit allow-list of retrievable documents
            truncate_history_to: Trim existing session history before appending

        Returns:
            ChatResponse with generated message and grounded citations.
        """
        if not self.is_initialized:
            await self.initialize()

        session_id = session_id or str(uuid.uuid4())

        # A browser that leaves the page abandons its request, not the work. The
        # next question must wait, or the late answer lands after it in history.
        key = conversation_key(owner_id, session_id)
        async with self._session_lock(key):
            return await self._answer(
                message,
                session_id,
                use_rag=use_rag,
                rag_top_k=rag_top_k,
                document_filter=document_filter,
                owner_id=owner_id,
                allowed_document_ids=allowed_document_ids,
                truncate_history_to=truncate_history_to,
            )

    def _session_lock(self, key: str) -> asyncio.Lock:
        return self._session_locks.setdefault(key, asyncio.Lock())

    async def _answer(
        self,
        message: str,
        session_id: str,
        *,
        use_rag: bool,
        rag_top_k: int,
        document_filter: Optional[str],
        owner_id: Optional[str],
        allowed_document_ids: Optional[List[str]],
        truncate_history_to: Optional[int],
    ) -> ChatResponse:
        """Run one turn. The caller holds the session's lock."""
        # What the question leaves goes to the passages first, best match first,
        # and then to the earlier messages, latest first.
        room = (
            self.llm.prompt_tokens
            - estimate_tokens(self.prompts.SYSTEM_PROMPT)
            - estimate_tokens(message)
            - 3 * LABEL_TOKENS
        )
        if room < MIN_CONTEXT_TOKENS:
            raise AppError(
                "This question is too long for the language model. Please shorten it.",
                422,
            )

        key = conversation_key(owner_id, session_id)
        if truncate_history_to is not None:
            await self.memory.truncate_session(key, truncate_history_to)

        await self.memory.add_user_message(key, message)
        # The last one is the question itself.
        history = (await self.memory.get_context_messages(key))[:-1]

        context = ""
        waiting = 0
        sources: List[Dict[str, Any]] = []
        grounded = False

        if use_rag:
            retrieval_result = await self.retrieval.retrieve(
                query=message,
                top_k=rag_top_k,
                owner_id=owner_id,
                max_context_tokens=room,
                document_ids=_narrowed(allowed_document_ids, document_filter),
            )

            context = retrieval_result.combined_context
            waiting = retrieval_result.documents_waiting
            # Cite only what the model read: the context has a length limit, so
            # the weakest matches may not fit in it.
            passages = retrieval_result.context_results
            grounded = bool(passages)
            sources = [
                {
                    "document_id": r.document_id,
                    "chunk_id": r.chunk_id,
                    "score": round(r.score, 4),
                    "page_number": r.metadata.get("page_number"),
                    "filename": r.metadata.get("filename"),
                    "content_preview": (
                        r.content[:200] + "..." if len(r.content) > 200 else r.content
                    ),
                }
                for r in passages
            ]

        history = _latest(history, min(HISTORY_TOKENS, room - estimate_tokens(context)))
        chat_messages = self.prompts.build_chat_messages(
            user_message=message,
            context=context if context else None,
            history=history,
        )

        retrieved_anything = grounded
        llm_failed = False
        try:
            reply = await self._generate_response(chat_messages)
        except LLMUnavailableError as exc:
            llm_failed = True
            reply = LLMReply(exc.message)
        response_text = reply.text

        # `grounded` promises the answer was *built from* the retrieved
        # passages. Retrieval succeeding is not enough: if generation failed
        # there is no answer to ground, and reporting True would put a
        # "grounded" badge and a citation list beside a failure notice.
        grounded = retrieved_anything and not llm_failed

        if use_rag and not retrieved_anything:
            # Say so rather than letting the model answer from parametric
            # memory while the UI shows an empty citation list.
            if _narrowed(allowed_document_ids, document_filter) == [] and document_filter:
                preamble = "You have no document with this ID, so nothing was searched. "
            elif waiting and document_filter:
                preamble = "This document cannot be searched yet. "
            elif waiting:
                preamble = (
                    f"{waiting} of your documents cannot be searched yet. I could not "
                    "find anything in the others that answers this. "
                )
            else:
                preamble = (
                    "I could not find anything in your indexed documents that answers "
                    "this. "
                )
            if not llm_failed:
                preamble += (
                    "Answering from general knowledge instead, so please "
                    "verify independently.\n\n"
                )
            response_text = preamble + response_text
        elif llm_failed and retrieved_anything:
            response_text += (
                " The sources below are the closest matches in your documents; "
                "read them directly to verify."
            )

        await self.memory.add_assistant_message(key, response_text)

        return ChatResponse(
            message=response_text,
            session_id=session_id,
            sources=sources,
            model=self.llm.settings.ollama_model,
            usage={
                "context_chunks": len(sources),
                "history_messages": len(history),
                "grounded": grounded,
                "answer_truncated": reply.truncated,
                "embeddings_are_real": self.retrieval.embeddings_are_real,
                "documents_waiting": waiting,
            },
        )

    async def _generate_response(self, messages: List[Dict[str, str]]) -> LLMReply:
        """Generate response from LLM."""
        # Combine messages into a single prompt
        prompt_parts = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")

        prompt_parts.append("Assistant:")
        full_prompt = "\n\n".join(prompt_parts)

        # Use LLM service's chat-specific method
        return await self.llm.generate_chat_response(full_prompt)

    async def get_session_history(
        self, session_id: str, owner_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Get one user's conversation. Empty if they have none by that id."""
        return await self.memory.get_conversation_history(
            conversation_key(owner_id, session_id)
        )

    async def clear_session(self, session_id: str, owner_id: Optional[str]) -> bool:
        """Clear one user's conversation. False if they have none by that id."""
        key = conversation_key(owner_id, session_id)
        async with self._session_lock(key):
            return await self.memory.clear_session(key)

    async def forget_document(self, document_id: str, owner_id: Optional[str]) -> None:
        """Clear the conversation the document viewer keeps for a document.

        It quotes a document that has just been deleted. Never raises: the
        delete has already succeeded.
        """
        try:
            await self.clear_session(f"doc-{document_id}", owner_id)
        except Exception:
            logger.exception(
                "Could not clear the conversation of deleted document %s", document_id
            )

    async def search_documents(
        self,
        query: str,
        top_k: int = 5,
        min_score: Optional[float] = None,
        owner_id: Optional[str] = None,
        allowed_document_ids: Optional[List[str]] = None,
        document_id: Optional[str] = None,
    ) -> RetrievalContext:
        """Search indexed documents, scoped to what the caller may read."""
        return await self.retrieval.retrieve(
            query=query,
            top_k=top_k,
            min_score=min_score,
            owner_id=owner_id,
            document_ids=_narrowed(allowed_document_ids, document_id),
        )

    async def get_stats(self) -> Dict[str, Any]:
        """Get chat service statistics."""
        retrieval_stats = await self.retrieval.get_stats()
        memory_stats = self.memory.get_stats()

        return {
            "initialized": self.is_initialized,
            "retrieval": retrieval_stats,
            "memory": memory_stats,
        }

    async def cleanup(self) -> None:
        """Clean up all resources."""
        await self.retrieval.cleanup()
        await self.memory.cleanup()
        await self.llm.close()
        self.is_initialized = False
        logger.info("ChatService cleaned up")
