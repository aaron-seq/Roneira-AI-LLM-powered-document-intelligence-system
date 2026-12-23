"""Persistence for documents and their retrievable chunks."""

from __future__ import annotations

import enum
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Final, Iterable, List, Optional, Sequence, Tuple, Union

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import defer

from backend.core.database import DatabaseManager
from backend.core.models import Document, DocumentChunk, DocumentStatus

logger = logging.getLogger(__name__)


class AnyOwner(enum.Enum):
    """The type of ``ANY_OWNER``."""

    ANY_OWNER = "any owner"


#: Passed as ``owner_id`` by work that serves no user: processing and clean-up.
ANY_OWNER: Final = AnyOwner.ANY_OWNER

Owner = Union[str, AnyOwner]


class DocumentRepository:
    """CRUD operations for the document lifecycle.

    Every read and delete needs an ``owner_id`` and filters on it, so an
    endpoint that leaves it out fails instead of leaking another user's
    documents. Background work says ``ANY_OWNER``.
    """

    def __init__(self, db_manager: DatabaseManager):
        self._db = db_manager

    # ---------------------------------------------------------------- create
    async def create(
        self,
        *,
        document_id: str,
        owner_id: str,
        filename: str,
        size_bytes: int,
        checksum: str,
        content_type: Optional[str] = None,
        file_extension: Optional[str] = None,
        storage_path: Optional[str] = None,
        processing_options: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """Record a newly accepted upload in the ``queued`` state."""
        async with self._db.get_session() as session:
            document = Document(
                id=document_id,
                owner_id=owner_id,
                filename=filename,
                size_bytes=size_bytes,
                checksum=checksum,
                content_type=content_type,
                file_extension=file_extension,
                storage_path=storage_path,
                status=DocumentStatus.QUEUED,
                progress=0,
                message="Queued for processing",
                processing_options=processing_options or {},
                doc_metadata={},
                ai_analysis={},
            )
            session.add(document)
            await session.flush()
            await session.refresh(document)
            return document

    # ------------------------------------------------------------------ read
    async def get(
        self,
        document_id: str,
        *,
        owner_id: Owner,
        with_text: bool = True,
    ) -> Optional[Document]:
        """Fetch one document of this owner.

        ``with_text=False`` skips ``extracted_text``, which can be megabytes.
        """
        async with self._db.get_session() as session:
            stmt = select(Document).where(Document.id == document_id)
            if not with_text:
                stmt = stmt.options(defer(Document.extracted_text, raiseload=True))
            if owner_id is not ANY_OWNER:
                stmt = stmt.where(Document.owner_id == owner_id)
            return (await session.execute(stmt)).scalar_one_or_none()

    async def list(
        self,
        *,
        owner_id: Owner,
        limit: int = 20,
        offset: int = 0,
        status_filter: Optional[str] = None,
    ) -> tuple[List[Document], int]:
        """Return a page of documents plus the total matching count.

        The total is what lets a client render real pagination; the previous
        implementation reported ``total = len(page)``, so the UI could never
        tell whether more documents existed.

        ``extracted_text`` is not loaded, and reading it from a listed document
        raises; use ``get`` for the full record.
        """
        async with self._db.get_session() as session:
            stmt = select(Document).options(
                defer(Document.extracted_text, raiseload=True)
            )
            count_stmt = select(func.count()).select_from(Document)

            if owner_id is not ANY_OWNER:
                stmt = stmt.where(Document.owner_id == owner_id)
                count_stmt = count_stmt.where(Document.owner_id == owner_id)

            if status_filter:
                try:
                    status = DocumentStatus(status_filter)
                except ValueError as exc:
                    raise ValueError(
                        f"Unknown status '{status_filter}'. Valid values: "
                        + ", ".join(s.value for s in DocumentStatus)
                    ) from exc
                stmt = stmt.where(Document.status == status)
                count_stmt = count_stmt.where(Document.status == status)

            stmt = stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)

            documents = list((await session.execute(stmt)).scalars().all())
            total = (await session.execute(count_stmt)).scalar_one()
            return documents, total

    async def get_chunks(
        self,
        document_id: str,
        *,
        owner_id: Owner,
        chunk_ids: Optional[Sequence[str]] = None,
    ) -> List[DocumentChunk]:
        """Load chunk citation metadata, optionally restricted to ``chunk_ids``."""
        async with self._db.get_session() as session:
            stmt = select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            if owner_id is not ANY_OWNER:
                stmt = stmt.where(DocumentChunk.owner_id == owner_id)
            if chunk_ids is not None:
                stmt = stmt.where(DocumentChunk.id.in_(list(chunk_ids)))
            stmt = stmt.order_by(DocumentChunk.chunk_index)
            return list((await session.execute(stmt)).scalars().all())

    async def owned_document_ids(self, owner_id: str) -> List[str]:
        """All non-failed document ids belonging to a user (for retrieval scoping)."""
        async with self._db.get_session() as session:
            stmt = select(Document.id).where(
                Document.owner_id == owner_id,
                Document.status != DocumentStatus.FAILED,
            )
            return list((await session.execute(stmt)).scalars().all())

    # ---------------------------------------------------------------- update
    async def update_progress(
        self,
        document_id: str,
        *,
        status: Optional[DocumentStatus] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
    ) -> Optional[Document]:
        """Advance the processing state machine."""
        async with self._db.get_session() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return None
            if status is not None:
                document.status = status
            if progress is not None:
                document.progress = max(0, min(100, progress))
            if message is not None:
                document.message = message
            await session.flush()
            await session.refresh(document)
            return document

    async def mark_failed(
        self,
        document_id: str,
        error: str,
        *,
        doc_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a processing failure with its reason.

        One statement, so a delete can't land between a read and the write.
        """
        async with self._db.get_session() as session:
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(
                    status=DocumentStatus.FAILED,
                    message="Processing failed",
                    # Errors can carry stack-trace-sized payloads; keep them bounded.
                    error=error[:4000],
                    # Search skips failed documents, whatever is still stored.
                    chunk_count=0,
                    completed_at=datetime.utcnow(),
                    **({"doc_metadata": doc_metadata} if doc_metadata else {}),
                )
            )

    async def fail_interrupted(self) -> List[Tuple[str, Optional[str]]]:
        """Fail documents a previous run left unfinished. Call only at startup.

        Processing lives inside the server process, so nothing else will ever
        finish them. With several server processes, one that starts would also
        fail what another is processing. ``WORKERS`` above 1 is refused, but
        ``uvicorn --workers`` is not noticed, so do not use it. Returns the
        ``(document_id, storage_path)`` of each.
        """
        unfinished = Document.status.in_(
            [DocumentStatus.QUEUED, DocumentStatus.PROCESSING]
        )
        async with self._db.get_session() as session:
            rows = await session.execute(
                select(Document.id, Document.storage_path).where(unfinished)
            )
            interrupted = [(row[0], row[1]) for row in rows]
            await session.execute(
                update(Document)
                .where(unfinished)
                .values(
                    status=DocumentStatus.FAILED,
                    message="Processing failed",
                    error=(
                        "The server restarted before this document was finished. "
                        "Delete it and upload it again."
                    ),
                    completed_at=datetime.utcnow(),
                )
            )
            return interrupted

    async def clear_storage_path(self, document_id: str) -> None:
        """Forget where a source file lived (after deleting it)."""
        async with self._db.get_session() as session:
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(storage_path=None)
            )

    @staticmethod
    async def _replace_chunks_in_session(
        session,
        document_id: str,
        owner_id: str,
        chunks: Iterable[Dict[str, Any]],
    ) -> int:
        await session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        count = 0
        for chunk in chunks:
            session.add(
                DocumentChunk(
                    id=chunk["chunk_id"],
                    document_id=document_id,
                    owner_id=owner_id,
                    chunk_index=chunk["chunk_index"],
                    content=chunk["content"],
                    page_number=chunk.get("page_number"),
                    start_char=chunk.get("start_char", 0),
                    end_char=chunk.get("end_char", 0),
                    token_estimate=chunk.get("token_estimate", 0),
                )
            )
            count += 1
        return count

    async def sync_chunks(
        self,
        document_id: str,
        owner_id: str,
        chunks: Iterable[Dict[str, Any]],
        *,
        chunk_count: int,
        embeddings_are_real: bool,
        extracted_text: Optional[str] = None,
        doc_metadata: Optional[Dict[str, Any]] = None,
        ai_analysis: Optional[Dict[str, Any]] = None,
        mark_completed: bool = False,
    ) -> Optional[Document]:
        """Atomically replace chunk rows and update document counts/completion.

        The text, metadata and analysis are kept as they are when left out.
        """
        async with self._db.get_session() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return None

            await self._replace_chunks_in_session(session, document_id, owner_id, chunks)

            document.chunk_count = chunk_count
            document.embeddings_are_real = embeddings_are_real
            if mark_completed:
                document.status = DocumentStatus.COMPLETED
                document.progress = 100
                document.message = "Processing complete"
                document.error = None
                document.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)
            if extracted_text is not None:
                document.extracted_text = extracted_text
            if doc_metadata is not None:
                document.doc_metadata = doc_metadata
                document.page_count = doc_metadata.get("pages")
                document.word_count = doc_metadata.get("word_count")
            if ai_analysis is not None:
                document.ai_analysis = ai_analysis

            await session.flush()
            await session.refresh(document)
            return document

    # ---------------------------------------------------------------- delete
    async def delete(self, document_id: str, *, owner_id: Owner) -> bool:
        """Delete a document and its chunks. Returns False if not found."""
        async with self._db.get_session() as session:
            stmt = select(Document).where(Document.id == document_id)
            if owner_id is not ANY_OWNER:
                stmt = stmt.where(Document.owner_id == owner_id)
            document = (await session.execute(stmt)).scalar_one_or_none()
            if document is None:
                return False
            await session.delete(document)
            return True

    async def expired_source_files(self, older_than_days: int) -> List[Tuple[str, str]]:
        """Return ``(document_id, storage_path)`` for files past retention."""
        if older_than_days <= 0:
            return []
        cutoff = datetime.utcnow() - timedelta(days=older_than_days)
        async with self._db.get_session() as session:
            stmt = select(Document.id, Document.storage_path).where(
                Document.storage_path.is_not(None), Document.created_at < cutoff
            )
            return [(row[0], row[1]) for row in (await session.execute(stmt)).all()]

    # ----------------------------------------------------------- aggregates
    async def stats(self, *, owner_id: Owner) -> Dict[str, Any]:
        """Counts by status plus indexing totals, for the dashboard."""
        async with self._db.get_session() as session:
            stmt = select(Document.status, func.count()).group_by(Document.status)
            totals_stmt = select(
                func.coalesce(func.sum(Document.chunk_count), 0),
                func.coalesce(func.sum(Document.word_count), 0),
            )
            if owner_id is not ANY_OWNER:
                stmt = stmt.where(Document.owner_id == owner_id)
                totals_stmt = totals_stmt.where(Document.owner_id == owner_id)

            by_status = {
                status.value if isinstance(status, DocumentStatus) else str(status): count
                for status, count in (await session.execute(stmt)).all()
            }
            total_chunks, total_words = (await session.execute(totals_stmt)).one()

            return {
                "by_status": by_status,
                "total_documents": sum(by_status.values()),
                "total_chunks": int(total_chunks or 0),
                "total_words": int(total_words or 0),
            }
