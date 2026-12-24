"""Document processing pipeline.

Flow for a single upload:

    validate -> stream to disk -> persist record -> extract text
             -> LLM enrichment -> chunk + embed + index -> persist result

Two behaviours changed relative to the original implementation and both are
load-bearing for the product:

* Processing state is written to the database, not a per-process dictionary,
  so a restart or a second worker does not lose (or hide) uploads.
* The source file is retained by default. Deleting it made every citation
  unverifiable — a user could be shown "page 7 of contract.pdf" with no way
  to open page 7. Retention is configurable for deployments that must not
  keep customer documents at rest.
"""

from __future__ import annotations

import asyncio
import functools
import math
import os
import time
import uuid
import weakref
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

from backend.common.extraction import ReadingQueue, extract_text_from_file
from backend.common.helpers import TextExtractionError
from backend.core.config import get_settings
from backend.core.models import DocumentStatus
from backend.observability.structured_logging import get_logger, with_correlation_id
from backend.repositories.document_repository import (
    ANY_OWNER,
    DocumentRepository,
    Owner,
)
from backend.services.document_insights import build_insights, summarise
from backend.services.file_validation import (
    ValidatedUpload,
    _remove_quietly,
    save_upload_stream,
)
from backend.services.local_llm_service import LocalLLMService
from backend.services.retrieval_service import RetrievalService
from backend.utils.exceptions import AppError, ProcessingError

logger = get_logger(__name__)

#: Seconds between attempts to record how a document ended.
RETRY_DELAYS = (1, 2, 4, 8, 15, 30, 60, 60, 60)

#: What documents in progress get to finish when the server stops.
SHUTDOWN_SECONDS = 5

DELETE_UNFINISHED = "Deleting this document did not finish. Please delete it again."


def _drop_malformed(analysis: Dict[str, Any]) -> None:
    """Remove model output of the wrong type, as if the model had left it out."""
    for name in ("summary", "document_type", "sentiment", "urgency"):
        value = analysis.get(name)
        if not isinstance(value, str) or not value.strip():
            analysis.pop(name, None)
    for name in ("key_points", "action_items"):
        value = analysis.get(name)
        analysis[name] = (
            [item for item in value if isinstance(item, str)]
            if isinstance(value, list)
            else []
        )
    # json.loads accepts NaN, and a response holding one cannot be sent.
    confidence = analysis.get("confidence")
    if not (isinstance(confidence, float) and math.isfinite(confidence)):
        analysis["confidence"] = None


def _one_at_a_time(method):
    """Never delete and re-index the same document at the same time."""

    @functools.wraps(method)
    async def run(self, document_id, *args, **kwargs):
        lock = self._locks.setdefault(document_id, asyncio.Lock())
        async with lock:
            return await method(self, document_id, *args, **kwargs)

    return run


class DocumentProcessorService:
    """Owns the document lifecycle from upload to indexed and queryable."""

    def __init__(
        self,
        repository: DocumentRepository,
        retrieval_service: RetrievalService,
        llm_service: Optional[LocalLLMService] = None,
    ):
        self.settings = get_settings()
        self.repository = repository
        # Shared with ChatService: one index, one embedding model, one cache.
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service or LocalLLMService()
        self._reading_queue = ReadingQueue()
        self._tasks: set[asyncio.Task[None]] = set()
        self._in_flight: set[str] = set()
        self._deleted_ids: set[str] = set()
        self._failed_deletes: set[str] = set()
        # Weak, so a lock goes away with its last user.
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    # ------------------------------------------------------------- lifecycle
    @with_correlation_id
    async def initialize(self) -> None:
        """Prepare the LLM.

        Its failure is tolerated: documents still get extracted and indexed.
        """
        try:
            await self.llm_service.initialize()
        except Exception as exc:
            logger.warning(
                "LLM unavailable; documents will be extracted and indexed "
                "without AI enrichment",
                error=str(exc),
            )

        logger.info("Document processor ready", ai_enrichment=self.ai_enabled)

    def start(self, processing: Coroutine[Any, Any, None]) -> None:
        """Process a document in a task that ends with this service.

        Uvicorn waits for the background tasks of a request, so with those a
        server could take minutes to stop.
        """
        task = asyncio.create_task(processing)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def close(self) -> None:
        """Let documents finish that are almost done, and stop the others.

        The next start marks those as interrupted.
        """
        if not self._tasks:
            return
        _, unfinished = await asyncio.wait(self._tasks, timeout=SHUTDOWN_SECONDS)
        for task in unfinished:
            task.cancel()
        await asyncio.gather(*unfinished, return_exceptions=True)

    @property
    def ai_enabled(self) -> bool:
        """True when LLM enrichment is available."""
        return getattr(self.llm_service, "is_available", self.llm_service.is_initialized)

    # ----------------------------------------------------------------- intake
    async def accept_upload(
        self,
        file,
        owner_id: str,
        processing_options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, ValidatedUpload]:
        """Validate and store an upload, returning its new document id.

        Args:
            file: Starlette ``UploadFile``.
            owner_id: Authenticated owner of the document.
            processing_options: Options recorded against the document.

        Returns:
            ``(document_id, ValidatedUpload)``.

        Raises:
            FileValidationError: if the upload is rejected.
        """
        document_id = str(uuid.uuid4())
        destination = self._storage_path(owner_id, document_id, file.filename)

        stored = await save_upload_stream(
            upload=file,
            destination=destination,
            max_bytes=self.settings.max_file_size,
        )

        try:
            await self.repository.create(
                document_id=document_id,
                owner_id=owner_id,
                filename=os.path.basename(file.filename),
                size_bytes=stored.size_bytes,
                checksum=stored.checksum,
                content_type=stored.detected_type,
                file_extension=stored.extension,
                storage_path=stored.path,
                processing_options=processing_options or {},
            )
        except Exception:
            # Without a row nothing would ever find this file to delete it.
            _remove_quietly(stored.path)
            raise

        logger.info(
            "Accepted upload",
            document_id=document_id,
            owner_id=owner_id,
            size_bytes=stored.size_bytes,
            detected_type=stored.detected_type,
        )
        return document_id, stored

    def _storage_path(self, owner_id: str, document_id: str, filename: str) -> str:
        """Build a collision-free storage path under the owner's directory.

        The stored name is derived from the document id, never from the
        user-supplied filename, so the original name cannot influence the path.
        """
        extension = os.path.splitext(filename or "")[1].lower()
        safe_owner = "".join(c for c in owner_id if c.isalnum() or c in "-_") or "unknown"
        directory = os.path.join(self.settings.upload_directory, safe_owner)
        return os.path.join(directory, f"{document_id}{extension}")

    async def _is_aborted(self, document_id: str) -> bool:
        """True if the document was deleted before or during processing."""
        if document_id in self._deleted_ids:
            return True
        document = await self.repository.get(
            document_id, owner_id=ANY_OWNER, with_text=False
        )
        return document is None

    async def _cleanup_aborted(self, document_id: str, file_path: str) -> None:
        """Remove the source file of a document deleted while it was processed."""
        try:
            os.remove(file_path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(
                "Could not remove aborted source file",
                document_id=document_id,
                error=str(exc),
            )
        logger.info(
            "Aborted document processing after deletion",
            document_id=document_id,
        )

    # ------------------------------------------------------------ processing
    @with_correlation_id
    async def process_document(
        self,
        document_id: str,
        owner_id: str,
        file_path: str,
        options: Dict[str, Any],
        filename: str,
        progress_callback: Optional[Callable] = None,
    ) -> None:
        """Run the full pipeline for one document.

        Never raises: failures are recorded on the document row and pushed to
        the progress callback, because this runs detached in a background task
        where an exception would otherwise vanish into the void.
        """
        started = time.perf_counter()
        file_extension = os.path.splitext(filename)[1].lstrip(".").lower() or "unknown"
        self._in_flight.add(document_id)

        try:
            # The document stays "queued" until it is this one's turn.
            async with self._reading_queue.turn(owner_id):
                if await self._is_aborted(document_id):
                    await self._cleanup_aborted(document_id, file_path)
                    return

                await self._advance(
                    document_id,
                    DocumentStatus.PROCESSING,
                    10,
                    "Extracting text",
                    progress_callback,
                )

                # Raises TextExtractionError with a message written for the user;
                # the handler below records it on the document.
                extracted_text, doc_metadata = await extract_text_from_file(file_path)
            doc_metadata = {**doc_metadata, "filename": filename}

            if await self._is_aborted(document_id):
                await self._cleanup_aborted(document_id, file_path)
                return

            await self._advance(
                document_id,
                DocumentStatus.PROCESSING,
                40,
                "Text extracted, analysing with AI",
                progress_callback,
            )

            ai_analysis = await self._enrich(extracted_text, doc_metadata, options)

            if await self._is_aborted(document_id):
                await self._cleanup_aborted(document_id, file_path)
                return

            await self._advance(
                document_id,
                DocumentStatus.PROCESSING,
                75,
                "Indexing for search",
                progress_callback,
            )

            index = await self.retrieval_service.prepare_index(
                document_id, extracted_text
            )

            if await self._is_aborted(document_id):
                await self._cleanup_aborted(document_id, file_path)
                return

            saved = await self.repository.save_index(
                document_id,
                owner_id,
                index.chunks,
                model=index.model,
                embeddings=index.embeddings,
                extracted_text=extracted_text,
                doc_metadata=doc_metadata,
                ai_analysis=ai_analysis,
                mark_completed=True,
            )
            if saved is None:
                await self._cleanup_aborted(document_id, file_path)
                return

            # An error from here on must not fail a document that is complete.
            await self._persistently(self._maybe_delete_source, document_id, file_path)
            await self._persistently(self._notify, document_id, progress_callback)

            duration = time.perf_counter() - started
            self._record_metrics("success", file_extension, duration)
            logger.info(
                "Document processed",
                document_id=document_id,
                chunks=len(index.chunks),
                duration_seconds=round(duration, 2),
            )

        except Exception as exc:
            if await self._persistently(self._is_aborted, document_id):
                await self._cleanup_aborted(document_id, file_path)
                return
            logger.error(
                "Document processing failed",
                document_id=document_id,
                error=str(exc),
                exc_info=True,
            )
            self._record_metrics("error", file_extension, time.perf_counter() - started)
            refused = getattr(exc, "metadata", None)
            await self._persistently(
                self.repository.mark_failed,
                document_id,
                # Only these are written for the uploader. Anything else can carry
                # paths or driver text, so it stays in the log above.
                str(exc)
                if isinstance(exc, (TextExtractionError, ProcessingError))
                else "This document could not be processed because of a server "
                "error. Please try uploading it again.",
                doc_metadata=refused and {**refused, "filename": filename},
            )
            await self._persistently(self._maybe_delete_source, document_id, file_path)
            await self._persistently(self._notify, document_id, progress_callback)
        finally:
            self._in_flight.discard(document_id)
            self._deleted_ids.discard(document_id)
            if document_id in self._failed_deletes:
                # It would otherwise look unfinished, or complete, for good.
                self._failed_deletes.discard(document_id)
                await self._persistently(
                    self.repository.mark_failed, document_id, DELETE_UNFINISHED
                )

    @staticmethod
    async def _persistently(step: Callable, *args, **kwargs) -> Any:
        """Repeat a step that needs the database until it works.

        What made a document fail is often the database itself, locked or
        restarting. Giving up at once would leave the document "processing" for
        good. After the last attempt, the next start of the service marks it.
        """
        for delay in (*RETRY_DELAYS, None):
            try:
                return await step(*args, **kwargs)
            except Exception as exc:
                if delay is None:
                    logger.error(
                        "The outcome of a document could not be saved",
                        document_id=args[0],
                        error=str(exc),
                    )
                    return None
                logger.warning(
                    "Saving the outcome of a document failed, trying again",
                    document_id=args[0],
                    error=str(exc),
                )
                await asyncio.sleep(delay)

    async def _enrich(
        self,
        extracted_text: str,
        doc_metadata: Dict[str, Any],
        options: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Analyse the document, using the LLM where it is available.

        Entities, personal-data detection and an extractive summary are derived
        from the text itself, so they are produced whether or not an LLM is
        reachable. That matters because no LLM is the ordinary case for a local
        run, and a document that yields nothing but its own text back is not
        worth much.
        """
        # Regex and word statistics over a large document are CPU-bound; keep
        # them off the event loop, as with OCR.
        insights = await asyncio.to_thread(build_insights, extracted_text)

        if not options.get("enhance_with_ai", True):
            return {
                **self._extractive_summary(extracted_text),
                "key_points": [],
                "enrichment": "skipped",
                **insights,
            }

        if not self.ai_enabled:
            await self.llm_service.check_recovery()

        if not self.ai_enabled:
            return {
                **self._extractive_summary(extracted_text),
                "key_points": [],
                "enrichment": "unavailable",
                **insights,
            }

        result = await self.llm_service.enhance_document_data(
            extracted_text, doc_metadata
        )
        # The full text is already stored on the document row; keeping a second
        # copy inside the JSON column doubled the storage for no benefit.
        result.pop("enhanced_text", None)
        _drop_malformed(result)

        if result.get("enrichment") != "completed" or not result.get("summary"):
            result.update(self._extractive_summary(extracted_text))
            result.setdefault("enrichment", "unavailable")
        else:
            result.setdefault("summary_source", "llm")

        # Pattern-derived entities are exact spans from the document, so they
        # supersede the model's recollection of them.
        result.update(insights)
        return result

    @_one_at_a_time
    async def reindex_document(
        self,
        document_id: str,
        owner_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Split, embed and store the text of an owned document again.

        ``content`` replaces the document's text, so it is analysed like the text
        of an upload.
        """
        document = await self.repository.get(document_id, owner_id=owner_id)
        if document is None:
            return None
        if document.status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING):
            # Processing would replace this text and its chunks when it finishes.
            raise ValueError(
                "This document is still being processed. Index it again once it "
                "has finished."
            )

        text_to_index = (
            content if content is not None else (document.extracted_text or "")
        )
        if not text_to_index.strip():
            raise ValueError("Document has no extracted text to index.")

        doc_metadata = document.doc_metadata or {}
        analysis = None
        replaced = text_to_index != document.extracted_text
        if replaced:
            # What was noted about reading the file says nothing about this text.
            doc_metadata = {
                name: value
                for name, value in doc_metadata.items()
                if not name.startswith("ocr_")
                and name
                not in (
                    "failed_pages",
                    "pages_without_text_layer",
                    "unreadable_characters",
                )
            }
            doc_metadata["word_count"] = len(text_to_index.split())
            analysis = await self._enrich(
                text_to_index, doc_metadata, document.processing_options or {}
            )

        result: Dict[str, Any] = {"document_id": document_id, "chunks_indexed": 0}
        try:
            index = await self.retrieval_service.prepare_index(
                document_id,
                text_to_index,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            saved = await self.repository.save_index(
                document_id,
                owner_id,
                index.chunks,
                model=index.model,
                embeddings=index.embeddings,
                client_metadata=metadata,
                # Search skips failed documents, so indexing one has to clear that.
                mark_completed=document.status == DocumentStatus.FAILED,
                extracted_text=text_to_index,
                doc_metadata=doc_metadata if replaced else None,
                ai_analysis=analysis,
            )
        except Exception as exc:
            logger.exception("Failed to index document", document_id=document_id)
            # Shown to the user, so only a message that was written for them.
            message = (
                exc.message
                if isinstance(exc, AppError)
                else "The document could not be indexed."
            )
            return {**result, "success": False, "error": message}

        if saved is None:
            return None
        return {
            **result,
            "chunks_indexed": len(index.chunks),
            "success": True,
            "embeddings_are_real": saved.embeddings_are_real,
        }

    @staticmethod
    def _extractive_summary(extracted_text: str) -> Dict[str, Any]:
        """Summarise without a model, naming which of the two things happened.

        ``summary_source`` distinguishes three cases so a reader is never
        shown a document as a summary of itself:

        ``llm``
            Prose written about the document by the language model.
        ``extractive``
            The document's own sentences, selected by word statistics.
        ``verbatim``
            The whole document, because it was too short to compress. Common
            for invoices and forms, which are tabular rather than prose.
        """
        summary = summarise(extracted_text)
        return {
            "summary": summary.text,
            "summary_source": "verbatim" if summary.is_verbatim else "extractive",
        }

    # --------------------------------------------------------------- helpers
    async def _advance(
        self,
        document_id: str,
        status: DocumentStatus,
        progress: int,
        message: str,
        callback: Optional[Callable],
    ) -> None:
        """Persist a progress step and push it to subscribers."""
        await self.repository.update_progress(
            document_id, status=status, progress=progress, message=message
        )
        await self._notify(document_id, callback)

    async def _notify(self, document_id: str, callback: Optional[Callable]) -> None:
        """Send the current document state to a progress callback."""
        if callback is None:
            return
        document = await self.repository.get(
            document_id, owner_id=ANY_OWNER, with_text=False
        )
        if document is None:
            return
        try:
            result = callback(document.to_status_dict())
            if result is not None and hasattr(result, "__await__"):
                await result
        except Exception as exc:
            # A lost connection is handled before this, so an error here is a
            # defect. It must be seen, but must not fail the document.
            logger.warning(f"Progress callback failed: {exc!r}")

    async def fail_interrupted(self) -> int:
        """Fail what a previous run left unfinished. Call only at startup."""
        interrupted = await self.repository.fail_interrupted()
        for document_id, storage_path in interrupted:
            if storage_path:
                await self._maybe_delete_source(document_id, storage_path)
        return len(interrupted)

    async def _maybe_delete_source(self, document_id: str, file_path: str) -> None:
        """Delete the source file when retention is disabled."""
        if self.settings.retain_source_files:
            return
        try:
            os.remove(file_path)
            await self.repository.clear_storage_path(document_id)
            logger.info(
                "Source file removed (retention disabled)", document_id=document_id
            )
        except FileNotFoundError:
            await self.repository.clear_storage_path(document_id)
        except OSError as exc:
            logger.warning(f"Could not remove source file: {exc}")

    @staticmethod
    def _record_metrics(status: str, document_type: str, duration: float) -> None:
        """Publish processing outcome, never failing the pipeline."""
        try:
            from backend.observability.metrics import get_metrics

            get_metrics().record_document_processed(
                status=status, document_type=document_type, latency_seconds=duration
            )
        except Exception as exc:  # pragma: no cover - metrics are best-effort
            logger.debug(f"Could not record processing metrics: {exc}")

    # ------------------------------------------------------------- retention
    async def purge_expired_sources(self) -> int:
        """Delete retained source files past ``SOURCE_RETENTION_DAYS``.

        Returns:
            Number of files removed.
        """
        expired = await self.repository.expired_source_files(
            self.settings.source_retention_days
        )
        removed = 0
        for document_id, path in expired:
            try:
                os.remove(path)
                removed += 1
            except OSError as exc:
                # A missing file is kept on record too: this may be the wrong
                # folder or a container without the volume, and the original
                # would then stay on the disk with nothing pointing to it.
                logger.warning(f"Retention purge failed for {path}: {exc}")
                continue
            await self.repository.clear_storage_path(document_id)

        if removed:
            logger.info(f"Retention purge removed {removed} source files")
        return removed

    # ------------------------------------------------------------ read paths
    async def get_document_status(
        self, document_id: str, *, owner_id: Owner
    ) -> Optional[Dict[str, Any]]:
        """Return the current status of a document, or None if not visible."""
        document = await self.repository.get(
            document_id, owner_id=owner_id, with_text=False
        )
        return document.to_status_dict() if document else None

    async def get_document(
        self, document_id: str, *, owner_id: Owner
    ) -> Optional[Dict[str, Any]]:
        """Return the full document record including extracted text."""
        document = await self.repository.get(document_id, owner_id=owner_id)
        return document.to_status_dict(include_text=True) if document else None

    async def list_documents(
        self,
        *,
        owner_id: Owner,
        limit: int = 20,
        offset: int = 0,
        status_filter: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Return a page of documents plus the total matching count."""
        documents, total = await self.repository.list(
            owner_id=owner_id,
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )
        return [d.to_status_dict() for d in documents], total

    @_one_at_a_time
    async def delete_document(self, document_id: str, owner_id: str) -> bool:
        """Delete a document, everything stored about it and its source file."""
        document = await self.repository.get(document_id, owner_id=owner_id)
        if document is None:
            return False

        self._deleted_ids.add(document_id)
        file_removed = False
        try:
            storage_path = document.storage_path
            if storage_path:
                try:
                    os.remove(storage_path)
                except FileNotFoundError:
                    logger.warning(
                        "The original file of a deleted document was not found. If "
                        "it was moved, delete it there",
                        document_id=document_id,
                        path=storage_path,
                    )
                except OSError as exc:
                    # The row holds the only record of where this file is.
                    raise ProcessingError(
                        "The original file could not be removed, so the document "
                        "was not deleted. Please try again.",
                        original_error=exc,
                    ) from exc
                file_removed = True
            return await self.repository.delete(document_id, owner_id=owner_id)
        except Exception:
            if document_id in self._in_flight:
                # The task still has to stop; it marks the row when it does.
                self._failed_deletes.add(document_id)
            else:
                kept = await self.repository.get(document_id, owner_id=owner_id)
                if kept and (
                    file_removed
                    or kept.status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING)
                ):
                    await self.repository.mark_failed(document_id, DELETE_UNFINISHED)
            raise
        finally:
            if document_id not in self._in_flight:
                self._deleted_ids.discard(document_id)

    async def stats(self, *, owner_id: Owner) -> Dict[str, Any]:
        """Aggregate document counts for dashboards."""
        return await self.repository.stats(owner_id=owner_id)
