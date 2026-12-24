"""
Chat and RAG API Models

Pydantic models for chat completion, RAG retrieval,
and document indexing API endpoints.
"""

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.common.helpers import MAX_TEXT_CHARS
from backend.core.config import get_settings

#: Characters of a search query. Chat refuses a longer message too.
MAX_QUERY_LENGTH = 10_000

#: Metadata of an indexed document. Every search result repeats it.
MAX_METADATA_CHARS = 10_000

_WAITING = (
    "How many of your documents were not searched, because they are still being "
    "processed or prepared for search."
)

# ============ Chat Models ============


class ChatMessageModel(BaseModel):
    """A single chat message."""

    role: str = Field(..., description="Message role: user, assistant, or system")
    content: str = Field(..., description="Message content")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"role": "user", "content": "What is this document about?"}
        }
    )


class ChatRequest(BaseModel):
    """Request for chat completion."""

    message: str = Field(..., description="User message", min_length=1)
    session_id: Optional[str] = Field(
        None, description="Session ID for conversation continuity"
    )
    use_rag: bool = Field(True, description="Whether to use RAG for context")
    rag_top_k: int = Field(5, description="Number of chunks to retrieve", ge=1, le=20)
    document_id: Optional[str] = Field(None, description="Filter to specific document")
    truncate_history_to: Optional[int] = Field(
        default=None,
        ge=0,
        description="Trim session history to this many messages before sending",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "Summarize the main points of this document",
                "session_id": "session-123",
                "use_rag": True,
                "rag_top_k": 5,
            }
        }
    )


class ChatSource(BaseModel):
    """A retrieved chunk cited in an answer.

    ``page_number`` and ``filename`` are what let a user verify a claim
    against the original document rather than trusting an opaque chunk id.
    """

    document_id: str
    chunk_id: str
    score: float
    content_preview: str
    page_number: Optional[int] = Field(
        default=None, description="Page the chunk came from, when paginated"
    )
    filename: Optional[str] = Field(default=None, description="Source filename")


class ChatResponse(BaseModel):
    """Response from chat completion."""

    message: str = Field(..., description="Assistant response")
    session_id: str = Field(..., description="Session ID")
    sources: List[ChatSource] = Field(
        default_factory=list, description="RAG sources used"
    )
    model: str = Field(..., description="Model used for generation")
    grounded: bool = Field(
        default=False,
        description=(
            "True when the answer was built from retrieved document context. "
            "False means the model answered without supporting sources."
        ),
    )
    answer_truncated: bool = Field(
        default=False,
        description="True when the model stopped at its length limit mid-answer.",
    )
    embeddings_are_real: bool = Field(
        default=False,
        description=(
            "False when retrieval ran on placeholder vectors because no "
            "embedding model was available; treat sources as unreliable."
        ),
    )
    documents_waiting: int = Field(default=0, description=_WAITING)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "Based on the document, the main points are...",
                "session_id": "session-123",
                "sources": [
                    {
                        "document_id": "doc-1",
                        "chunk_id": "doc-1_chunk_0",
                        "score": 0.85,
                        "content_preview": "The document discusses...",
                    }
                ],
                "model": "llama3.2:3b",
            }
        }
    )


# ============ RAG Models ============


class SearchRequest(BaseModel):
    """Request for semantic search."""

    query: str = Field(
        ..., description="Search query", min_length=1, max_length=MAX_QUERY_LENGTH
    )
    top_k: int = Field(5, description="Number of results", ge=1, le=50)
    document_id: Optional[str] = Field(None, description="Filter to specific document")
    min_score: float = Field(0.0, description="Minimum similarity score", ge=0, le=1)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"query": "financial projections for 2024", "top_k": 10}
        }
    )


class SearchResult(BaseModel):
    """Single search result."""

    document_id: str
    chunk_id: str
    content: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Response from semantic search."""

    query: str
    results: List[SearchResult]
    total_results: int
    embeddings_are_real: bool = Field(
        default=False,
        description="False when results come from placeholder vectors.",
    )
    documents_waiting: int = Field(default=0, description=_WAITING)


class IndexDocumentRequest(BaseModel):
    """Request to index a document for RAG."""

    document_id: Optional[str] = Field(
        default=None,
        description="Ignored; the document is identified by the URL path.",
    )
    content: Optional[str] = Field(
        default=None,
        description=(
            "Text that replaces the document's own; its summary, word count and "
            "other analysis are made again. Left out: the stored text is indexed"
        ),
        max_length=MAX_TEXT_CHARS,
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Returned with each search result from this document. At most "
            f"{MAX_METADATA_CHARS:,} characters as JSON"
        ),
    )
    chunk_size: Optional[int] = Field(
        None, description="Chunk size; the server's when left out", ge=100, le=5000
    )
    chunk_overlap: Optional[int] = Field(
        None,
        description="Overlap between chunks; the server's or less when left out",
        ge=0,
        le=1000,
    )

    @field_validator("metadata")
    @classmethod
    def _limit_metadata(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if value and len(json.dumps(value, ensure_ascii=False)) > MAX_METADATA_CHARS:
            raise ValueError(
                f"metadata may take at most {MAX_METADATA_CHARS:,} characters"
            )
        return value

    @field_validator("content")
    @classmethod
    def _reject_blank_content(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.strip():
            raise ValueError("content must not be empty when provided")
        return value

    @model_validator(mode="after")
    def _fill_in_and_check_chunk_settings(self) -> "IndexDocumentRequest":
        settings = get_settings()
        if self.chunk_size is None:
            self.chunk_size = settings.chunk_size
        if self.chunk_overlap is None:
            # A small chunk gets the same share of overlap as a normal one.
            share = self.chunk_size * settings.chunk_overlap // settings.chunk_size
            self.chunk_overlap = min(settings.chunk_overlap, share)
        elif self.chunk_overlap > self.chunk_size // 2:
            # Nearly as large as the chunk, it would store every word many times.
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) may be at most half of "
                f"chunk_size ({self.chunk_size})"
            )
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "doc-123",
                "content": "Full document text content...",
                "metadata": {"filename": "report.pdf", "author": "John Doe"},
            }
        }
    )


class IndexDocumentResponse(BaseModel):
    """Response from document indexing."""

    document_id: str
    chunks_indexed: int
    success: bool
    error: Optional[str] = None
    embeddings_are_real: bool = False


# ============ Memory Models ============


class ConversationHistoryResponse(BaseModel):
    """Response containing conversation history."""

    session_id: str
    messages: List[ChatMessageModel]
    message_count: int


# ============ Statistics Models ============


class RAGStatsResponse(BaseModel):
    """Statistics for RAG system."""

    vector_store: Dict[str, Any]
    embedding_cache: Dict[str, Any]
    memory: Dict[str, Any]
    guardrails: Dict[str, Any]
    embeddings_are_real: bool = False
    degraded_reason: Optional[str] = Field(
        default=None,
        description="Why real embeddings are unavailable, when applicable.",
    )
