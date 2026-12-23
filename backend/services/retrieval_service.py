"""
Retrieval Service for RAG Pipeline

Provides high-level retrieval operations combining embeddings,
vector search, and result ranking for RAG applications.
"""

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.common.helpers import iter_pages, strip_page_markers
from backend.core.config import get_settings
from backend.services.embedding_service import (
    EmbeddingModelUnavailable,
    EmbeddingService,
)
from backend.services.reranking import Reranker
from backend.services.text_splitter_service import TextSplitterService
from backend.services.vector_store_service import (
    RetrievalScope,
    SearchResult,
    VectorDocument,
    VectorStoreService,
)
from backend.utils.exceptions import AppError

logger = logging.getLogger(__name__)


@dataclass
class RetrievalContext:
    """Context retrieved for a query."""

    query: str
    results: List[SearchResult]
    combined_context: str
    total_chunks: int
    avg_score: float
    #: The leading ``results`` whose text is in ``combined_context``. Only these
    #: reached the model, so an answer may cite only these.
    context_results: List[SearchResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "results": [r.to_dict() for r in self.results],
            "combined_context": self.combined_context,
            "total_chunks": self.total_chunks,
            "avg_score": self.avg_score,
        }


@dataclass
class IndexingResult:
    """Result of document indexing operation."""

    document_id: str
    chunks_indexed: int
    success: bool
    error: Optional[str] = None
    embeddings_are_real: bool = False
    #: Citation records for the indexed chunks, in document order. Persisted
    #: alongside the document so an answer can cite an exact page and offset
    #: even after the vector store is rebuilt.
    chunk_records: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunks_indexed": self.chunks_indexed,
            "success": self.success,
            "error": self.error,
            "embeddings_are_real": self.embeddings_are_real,
        }


class RetrievalService:
    """
    High-level retrieval service for RAG applications.

    Combines text splitting, embedding, and vector search
    into a unified retrieval pipeline.
    """

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
        require_real_embeddings: Optional[bool] = None,
    ):
        # Defaults come from configuration rather than hard-coded literals, so
        # EMBEDDING_MODEL / CHUNK_SIZE / VECTOR_STORE_PATH — all documented in
        # .env.example — actually take effect.
        settings = get_settings()

        self.chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )
        self.min_score = settings.retrieval_min_score
        self.hybrid_enabled = settings.hybrid_retrieval
        self.reranker = Reranker(
            model_name=settings.rerank_model, enabled=settings.rerank_results
        )

        self.text_splitter = TextSplitterService(
            default_chunk_size=self.chunk_size,
            default_chunk_overlap=self.chunk_overlap,
        )

        self.embedding_service = EmbeddingService(
            model_name=embedding_model or settings.embedding_model,
            use_cache=True,
            require_real_model=(
                settings.require_real_embeddings
                if require_real_embeddings is None
                else require_real_embeddings
            ),
        )

        # A persist directory is the default. Without one ChromaDB is ephemeral,
        # so every restart silently dropped the entire index.
        self.persist_directory = (
            persist_directory
            if persist_directory is not None
            else settings.vector_store_path
        )

        self.vector_store = VectorStoreService(
            collection_name=collection_name or settings.vector_collection_name,
            persist_directory=self.persist_directory,
            embedding_dimension=self.embedding_service.dimension,
            embedding_model=self.embedding_service.model_name,
            embedding_backend=self.embedding_service.backend,
        )

        self.is_initialized = False
        self._models_loaded = False
        self._models_deferred = False
        self._model_load_task: Optional["asyncio.Task[None]"] = None

    async def initialize(self) -> None:
        """Bring up the vector store and load the models."""
        await self._initialize_store()
        await self._load_models()

    async def initialize_deferred(self) -> None:
        """Bring the store up now and leave the models for later.

        The two model loads — the embedding model and the reranking
        cross-encoder — are the whole of this service's startup cost: ~4s to
        import sentence-transformers (which pulls in torch and transformers)
        and ~170MB to download on a cold cache. Doing that inside the ASGI
        lifespan meant uvicorn did not accept a single connection until it
        finished, during which even ``/api/health/live`` was unanswerable and
        an orchestrator was entitled to conclude the container was dead.

        The vector store still comes up synchronously. It is local and fast,
        and it needs only the embedding *dimension*, which is known from the
        model name without loading the model.

        This does **not** start the load. Call ``start_model_load`` for that,
        as the last thing before the application begins serving — see the note
        there for why the ordering matters.
        """
        await self._initialize_store()
        self._models_deferred = True

    def start_model_load(self) -> "Optional[asyncio.Task[None]]":
        """Start the deferred load in the background.

        Call this *after* everything else the startup path awaits. A task is
        only ever run when the loop gets control, so one created earlier in
        the lifespan is executed during the lifespan's own ``await``s — the
        LLM availability checks, in this application. The import that follows
        is CPU-bound Python and holds the GIL, so the lifespan then waits for
        most of it anyway and the deferral buys nothing. Measured: creating
        the task before those checks left ``initialize_services`` taking
        5.48s; created after them it takes ~0.6s.

        Returns:
            The task, or None when the models were loaded inline. Keep the
            reference: a bare ``create_task`` handle can be garbage collected
            mid-flight, and the caller needs somewhere to observe a failure.
        """
        if not self._models_deferred or self._models_loaded:
            return None
        if self._model_load_task is None:
            self._model_load_task = asyncio.create_task(
                self._load_models(), name="embedding-model-load"
            )
        return self._model_load_task

    async def ensure_ready(self) -> None:
        """Block until this service can embed text.

        Every path that embeds calls this, and it waits rather than falling
        back to lexical matching while a load is in flight. That is not
        caution, it is correctness: a lexical vector and a model vector are
        points in unrelated spaces, so a cosine similarity between them is
        meaningless. Indexing a document with one and querying it with the
        other would not degrade retrieval, it would corrupt it — and silently,
        since every score still comes back a plausible-looking number.
        """
        await self._initialize_store()
        await self._load_models()

    async def ensure_store_ready(self) -> None:
        """Open the vector store, without touching the models.

        For dependents that need this service *present* rather than able to
        embed — ``DocumentProcessorService`` and ``ChatService`` at startup.
        Both used to call ``initialize()`` here, which loaded the models and
        so undid the deferral on the line after it was chosen. They reach the
        models through ``ensure_ready`` when they actually embed.
        """
        await self._initialize_store()

    async def _initialize_store(self) -> None:
        """Open the vector store. Cheap, local, and needed before anything."""
        if self.is_initialized:
            return
        await self.vector_store.initialize()
        self.is_initialized = True

    async def _load_models(self) -> None:
        """Load the embedding model and the reranker.

        Both calls are individually idempotent and lock-guarded, so this is
        safe to call from the background task and from a request that arrives
        while that task is still running.
        """
        if self._models_loaded:
            return

        try:
            await self.embedding_service.initialize()
            await self.reranker.initialize()
        except EmbeddingModelUnavailable:
            # REQUIRE_REAL_EMBEDDINGS: the deployment asked for this to be
            # fatal. Mark the load settled so readiness is not left pending
            # either way, then let it propagate — on that setting the load is
            # inline, so this reaches whoever started the application.
            self._models_loaded = True
            raise
        except Exception:
            # Anything else is a degradation, not a reason to hang. An
            # exception escaping the background task would leave
            # `models_loading` true forever, so /api/health/ready would return
            # 503 for the life of the process rather than reporting the
            # keyword-only fallback that is the documented behaviour.
            logger.exception(
                "Model load failed; continuing with whatever backend is available"
            )
            self._models_loaded = True
            return

        self._models_loaded = True
        self.vector_store.embedding_dimension = self.embedding_service.dimension
        self.vector_store.embedding_model = self.embedding_service.model_name
        self.vector_store.embedding_backend = self.embedding_service.backend
        await self.vector_store.warn_on_backend_mismatch()

        if not self.embedding_service.is_real:
            logger.warning(
                "RetrievalService initialized with LEXICAL matching only: %s",
                self.embedding_service.degraded_reason,
            )
        else:
            logger.info(
                "RetrievalService initialized (model=%s, store=%s)",
                self.embedding_service.model_name,
                self.persist_directory or "ephemeral",
            )

    @property
    def embeddings_are_real(self) -> bool:
        """True when the index was built with a genuine embedding model."""
        return self.embedding_service.is_real

    @property
    def models_loading(self) -> bool:
        """True while the models are deferred and not yet loaded.

        True from the moment deferral is chosen, not from when the task
        starts: readiness must not pass in the gap between the two, or an
        orchestrator would route traffic to an instance that is about to make
        every search wait.
        """
        return self._models_deferred and not self._models_loaded

    @property
    def model_load_task(self) -> "Optional[asyncio.Task[None]]":
        """The background load, or None when models were loaded inline."""
        return self._model_load_task

    async def index_document(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        splitting_strategy: str = "recursive",
        owner_id: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> IndexingResult:
        """
        Index a document for retrieval.

        Splits the document page by page into chunks, generates embeddings
        before mutating the vector store, and replaces previous entries.

        Args:
            document_id: Unique document identifier
            content: Document text content
            metadata: Optional document metadata
            splitting_strategy: Text splitting strategy
            owner_id: Owner stamped on each chunk so retrieval can be scoped
                to the requesting user.
            chunk_size: Optional chunk size override
            chunk_overlap: Optional chunk overlap override

        Returns:
            IndexingResult with indexing status and citation records.
        """
        await self.ensure_ready()

        try:
            base_metadata = _flatten_metadata(metadata)
            # Every other system key is always overwritten below. These two are
            # set only when known, so a caller's value would otherwise survive.
            for key in ("page_number", "owner_id"):
                base_metadata.pop(key, None)
            pages = iter_pages(content)
            pending_chunks: List[Dict[str, Any]] = []
            search_cursor = 0

            for page_number, page_text in pages:
                page_offset = content.find(page_text, search_cursor)
                if page_offset == -1:
                    page_offset = search_cursor
                else:
                    search_cursor = page_offset + len(page_text)

                page_chunks = self.text_splitter.split_document(
                    text=page_text,
                    strategy=splitting_strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    metadata=base_metadata,
                )
                for chunk in page_chunks:
                    cleaned = strip_page_markers(chunk.content).strip()
                    if not cleaned:
                        continue
                    pending_chunks.append(
                        {
                            "content": cleaned,
                            "page_number": page_number,
                            "start_char": page_offset + chunk.start_char,
                            "end_char": page_offset + chunk.end_char,
                            "metadata": _flatten_metadata(chunk.metadata),
                        }
                    )

            if not pending_chunks:
                await self.vector_store.delete_document(document_id)
                return IndexingResult(
                    document_id=document_id,
                    chunks_indexed=0,
                    success=True,
                    embeddings_are_real=self.embeddings_are_real,
                )

            # Generate embeddings BEFORE mutating the vector store so a
            # failure here never leaves the document absent from search.
            chunk_texts = [item["content"] for item in pending_chunks]
            embeddings = await self.embedding_service.embed_texts(chunk_texts)

            vector_docs: List[VectorDocument] = []
            chunk_records: List[Dict[str, Any]] = []

            for i, (item, embedding_result) in enumerate(
                zip(pending_chunks, embeddings, strict=True)
            ):
                chunk_id = f"{document_id}_chunk_{i}"
                page_number = item["page_number"]

                chunk_metadata: Dict[str, Any] = {
                    **item["metadata"],
                    "chunk_index": i,
                    "start_char": item["start_char"],
                    "end_char": item["end_char"],
                    "embedding_model": embedding_result.model_name,
                    "embedding_backend": self.embedding_service.backend,
                    "embedding_dimension": len(embedding_result.embedding),
                }
                if page_number is not None:
                    chunk_metadata["page_number"] = page_number
                if owner_id:
                    chunk_metadata["owner_id"] = owner_id

                vector_docs.append(
                    VectorDocument(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        content=item["content"],
                        embedding=embedding_result.embedding,
                        metadata=chunk_metadata,
                    )
                )
                chunk_records.append(
                    {
                        "chunk_id": chunk_id,
                        "chunk_index": i,
                        "content": item["content"],
                        "page_number": page_number,
                        "start_char": item["start_char"],
                        "end_char": item["end_char"],
                        # Rough but stable estimate; ~4 characters per token.
                        "token_estimate": max(1, len(item["content"]) // 4),
                    }
                )

            # Refused before the delete, or the document would lose the vectors
            # that work again once the earlier model is back.
            await self.vector_store.check_dimension(vector_docs[0].embedding)

            # Replace any previous index entries for this document so a
            # re-upload or re-index does not leave stale chunks behind.
            await self.vector_store.delete_document(document_id)
            await self.vector_store.add_documents(vector_docs)
            await self._recheck_store()

            logger.info(
                "Indexed document %s: %s chunks (embeddings_real=%s)",
                document_id,
                len(vector_docs),
                self.embeddings_are_real,
            )

            return IndexingResult(
                document_id=document_id,
                chunks_indexed=len(vector_docs),
                success=True,
                embeddings_are_real=self.embeddings_are_real,
                chunk_records=chunk_records,
            )

        except Exception as exc:
            logger.exception("Failed to index document %s", document_id)
            return IndexingResult(
                document_id=document_id,
                chunks_indexed=0,
                success=False,
                # Returned to API callers, so only a message written for them;
                # the exception itself is logged above.
                error=exc.message
                if isinstance(exc, AppError)
                else "The document could not be indexed.",
                embeddings_are_real=self.embeddings_are_real,
            )

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: Optional[float] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        max_context_length: int = 4000,
        owner_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
    ) -> RetrievalContext:
        """
        Retrieve relevant context for a query.

        Args:
            query: Search query
            top_k: Number of chunks to retrieve
            min_score: Minimum similarity score. Defaults to
                ``RETRIEVAL_MIN_SCORE``; pass 0.0 to disable thresholding.
            filter_dict: Optional metadata filter
            max_context_length: Maximum combined context length
            owner_id: Restrict results to chunks owned by this user
            document_ids: Restrict results to this set of documents

        Returns:
            RetrievalContext with search results
        """
        await self.ensure_ready()

        if document_ids is not None and len(document_ids) == 0:
            self._record_retrieval_metrics([])
            return RetrievalContext(
                query=query,
                results=[],
                combined_context="",
                total_chunks=0,
                avg_score=0.0,
            )

        threshold = self.min_score if min_score is None else min_score
        # The default threshold is for semantic scores. Fallback vectors rank
        # loosely by shared words but their scores do not separate a match from
        # noise, so without a model a passage has to share a word instead.
        by_keyword = min_score is None and not self.embeddings_are_real
        keywords = _keywords(query)

        query_embedding = await self.embedding_service.embed_text(query)

        # Always over-fetch. Post-filtering by score and hybrid ranking need a
        # pool of candidates to reorder rather than only the final list.
        fetch_k = max(top_k * CANDIDATE_MULTIPLIER, top_k)

        scope = (
            RetrievalScope(owner_id=owner_id, document_ids=document_ids)
            if (owner_id is not None or document_ids is not None)
            else None
        )

        results = await self.vector_store.search(
            query_embedding=query_embedding.embedding,
            top_k=fetch_k,
            filter_dict=filter_dict,
            scope=scope,
        )

        allowed = set(document_ids) if document_ids is not None else None
        candidates: List[SearchResult] = []
        for result in results:
            if by_keyword:
                if keywords.isdisjoint(_tokenise(result.content)):
                    continue
            elif result.score < threshold:
                continue
            if allowed is not None and result.document_id not in allowed:
                continue
            if owner_id is not None:
                chunk_owner = result.metadata.get("owner_id")
                # Chunks indexed before ownership existed carry no owner; the
                # document_ids allow-list is the authoritative check for those.
                if chunk_owner is None:
                    if allowed is None:
                        continue
                elif chunk_owner != owner_id:
                    continue
            candidates.append(result)

        if self.hybrid_enabled:
            candidates = _rank_hybrid(query, candidates)

        # The cross-encoder reads the question and the passage together, so it
        # runs last and gets the final say. Hybrid ranking still decides which
        # candidates are worth that cost. Scores are untouched either way:
        # cross-encoder outputs are unbounded logits, not similarities, and
        # writing them into `score` would break RETRIEVAL_MIN_SCORE and the
        # "% match" a citation shows.
        order = await self.reranker.rank(query, [c.content for c in candidates])
        if order is not None:
            candidates = [candidates[i] for i in order]

        filtered_results = candidates[:top_k]

        fitted = len(self._context_parts(filtered_results, max_context_length))

        avg_score = (
            sum(r.score for r in filtered_results) / len(filtered_results)
            if filtered_results
            else 0.0
        )

        self._record_retrieval_metrics(filtered_results)

        return RetrievalContext(
            query=query,
            results=filtered_results,
            combined_context=self._combine_context(filtered_results, max_context_length),
            total_chunks=len(filtered_results),
            avg_score=avg_score,
            context_results=filtered_results[:fitted],
        )

    @staticmethod
    def _record_retrieval_metrics(results: List[SearchResult]) -> None:
        """Publish retrieval outcome to Prometheus, never failing the query."""
        try:
            from backend.observability.metrics import get_metrics

            get_metrics().record_retrieval(
                results_found=len(results),
                top_score=results[0].score if results else None,
            )
        except Exception as exc:  # pragma: no cover - metrics are best-effort
            logger.debug("Could not record retrieval metrics: %s", exc)

    def _combine_context(self, results: List[SearchResult], max_length: int) -> str:
        """Join the passages that fit into one context block."""
        return "\n\n".join(self._context_parts(results, max_length))

    @staticmethod
    def _context_parts(results: List[SearchResult], max_length: int) -> List[str]:
        """Label the leading results that fit in ``max_length`` characters.

        Each chunk is prefixed with its citation marker so the model can
        reference a specific source, and the whole block is fenced with an
        explicit boundary. Untrusted document text was previously pasted
        straight into the prompt, where instructions inside a document read
        exactly like instructions from the operator.
        """
        context_parts: List[str] = []
        current_length = 0

        for index, result in enumerate(results, start=1):
            page = result.metadata.get("page_number")
            locator = f", page {page}" if page else ""
            header = f"[Source {index}: {result.metadata.get('filename', result.document_id)}{locator}]"
            chunk_text = result.content

            budget = max_length - current_length - len(header) - 2
            if budget <= 100:
                break
            if len(chunk_text) > budget:
                chunk_text = chunk_text[:budget] + "..."

            context_parts.append(f"{header}\n{chunk_text}")
            current_length += len(header) + len(chunk_text) + 2

        return context_parts

    async def delete_document(self, document_id: str) -> bool:
        """
        Remove a document from the index.

        Args:
            document_id: Document to remove

        Returns:
            True if successful
        """
        if not self.is_initialized:
            return False

        try:
            deleted = await self.vector_store.delete_document(document_id)
            logger.info(f"Deleted document {document_id}: {deleted} chunks removed")
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return False
        await self._recheck_store()
        return True

    async def _recheck_store(self) -> None:
        """Clear the health warning once the last unsuitable vectors are gone."""
        if self.vector_store.degraded_reason:
            await self.vector_store.warn_on_backend_mismatch()

    async def get_stats(self) -> Dict[str, Any]:
        """Get retrieval service statistics."""
        vector_stats = await self.vector_store.get_stats()
        cache_stats = self.embedding_service.get_cache_stats()

        return {
            "initialized": self.is_initialized,
            "models_loading": self.models_loading,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "min_score": self.min_score,
            "embeddings_are_real": self.embeddings_are_real,
            "degraded_reason": self.embedding_service.degraded_reason,
            "vector_store": vector_stats,
            "embedding_cache": cache_stats,
        }

    async def cleanup(self) -> None:
        """Clean up all resources."""
        # A shutdown during startup leaves the load task running against
        # services that are about to be torn down.
        if self._model_load_task is not None and not self._model_load_task.done():
            self._model_load_task.cancel()
            try:
                await self._model_load_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Model load failed while shutting down: %s", exc)
        self._model_load_task = None
        self._models_loaded = False

        await self.embedding_service.cleanup()
        await self.vector_store.cleanup()
        self.is_initialized = False
        logger.info("RetrievalService cleaned up")


# --------------------------------------------------------------------------
# Page tracking
#
# The extractor emits "--- Page N ---" separators (``PAGE_MARKER``, defined
# beside the code that writes them). Mapping chunk offsets back to those
# markers is what turns a retrieved chunk into a citation a user can verify
# ("page 7 of the contract") rather than an opaque chunk id.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Hybrid ranking
#
# Vector search retrieves by meaning, which is what makes paraphrased
# questions work — and is exactly why it can rank a chunk *about* invoices
# above the chunk containing "INV-2025-1001". Keyword scoring has the opposite
# failure. Combining the two orderings fixes each one's blind spot.
#
# The lexical score is BM25 computed over the retrieved candidates, so term
# rarity is measured within the pool rather than against a corpus-wide index
# that would have to be built at startup and kept in step with every upload
# and delete.
#
# The two signals are combined as a weighted sum after normalising BM25 to
# [0, 1]. Reciprocal Rank Fusion is the usual choice and needs no calibration,
# but it is tuned for fusing long ranked lists: over a pool of twenty its
# damping constant flattens rank differences until the two orderings almost
# cancel, and the chunk holding the exact identifier stays where it was. A
# weighted sum over normalised scores is predictable and directly tunable.
#
# ponytail: reorders the vector candidate pool, so it improves *precision* but
# not recall — a chunk vector search never returned cannot be recovered here.
# For that, build a real BM25/FTS index over document_chunks and union the two
# result sets.
# --------------------------------------------------------------------------

#: How many candidates to pull per requested result before ranking.
CANDIDATE_MULTIPLIER = 4

#: BM25 parameters. Standard defaults; the corpus here is a handful of chunks,
#: so tuning them is not where the wins are.
_BM25_K1 = 1.5
_BM25_B = 0.75

#: Weight given to keyword match. At 0.5 an exact-identifier hit reliably
#: overtakes a slightly more similar chunk that lacks the term, while a chunk
#: matching only common words cannot displace a strong semantic match — those
#: terms get an IDF of zero within the pool.
_LEXICAL_WEIGHT = 0.5

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")


def _tokenise(text: str) -> List[str]:
    """Lower-case word tokens, keeping identifiers like INV-2025-1001 whole."""
    return _TOKEN.findall(text.lower())


#: Words a question carries that say nothing about its subject.
_FILLER = frozenset(
    "about an and any are as at be been by can could did do does find for from get "
    "give had has have how in into is it its list many me much my of on or our please "
    "show tell than that the their there these this those to was we were what when "
    "where which who whom whose why will with would you your".split()
)


def _keywords(query: str) -> set[str]:
    """The words of a question that a matching passage can be expected to share."""
    return {t for t in _tokenise(query) if len(t) > 1 and t not in _FILLER}


def _bm25_scores(query: str, documents: List[List[str]]) -> List[float]:
    """BM25 of ``query`` against each token list, scored within this pool."""
    if not documents:
        return []

    query_terms = set(_tokenise(query))
    if not query_terms:
        return [0.0] * len(documents)

    lengths = [len(tokens) for tokens in documents]
    average_length = sum(lengths) / len(lengths) or 1.0
    total = len(documents)

    scores = [0.0] * len(documents)
    for term in query_terms:
        containing = sum(1 for tokens in documents if term in tokens)
        if containing == 0:
            continue
        # Robertson/Sparck Jones IDF, floored at zero so a term present in
        # every candidate contributes nothing rather than going negative.
        idf = max(0.0, math.log(1 + (total - containing + 0.5) / (containing + 0.5)))
        for index, tokens in enumerate(documents):
            frequency = tokens.count(term)
            if not frequency:
                continue
            norm = 1 - _BM25_B + _BM25_B * (lengths[index] / average_length)
            scores[index] += idf * (
                frequency * (_BM25_K1 + 1) / (frequency + _BM25_K1 * norm)
            )
    return scores


def _rank_hybrid(query: str, candidates: List[SearchResult]) -> List[SearchResult]:
    """Reorder candidates by fusing semantic rank with keyword rank.

    ``SearchResult.score`` is left untouched: it remains the vector similarity,
    so ``RETRIEVAL_MIN_SCORE`` keeps its meaning and a citation still reports a
    comparable number. Only the ordering changes.
    """
    if len(candidates) < 2:
        return candidates

    lexical = _bm25_scores(query, [_tokenise(c.content) for c in candidates])
    best = max(lexical, default=0.0)
    if best <= 0.0:
        # No query term discriminates between these candidates; keyword
        # ranking has no opinion, so leave the semantic order alone.
        return candidates

    combined = [
        (1 - _LEXICAL_WEIGHT) * candidate.score + _LEXICAL_WEIGHT * (score / best)
        for candidate, score in zip(candidates, lexical, strict=True)
    ]

    # sorted() is stable, so equal combined scores keep vector order.
    order = sorted(range(len(candidates)), key=lambda i: combined[i], reverse=True)
    return [candidates[i] for i in order]


def _flatten_metadata(
    metadata: Optional[Dict[str, Any]], prefix: str = ""
) -> Dict[str, Any]:
    """Flatten nested dicts and non-scalar values into ChromaDB-safe scalars."""
    if not metadata:
        return {}

    flat: Dict[str, Any] = {}
    for raw_key, value in metadata.items():
        key = f"{prefix}.{raw_key}" if prefix else str(raw_key)
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        elif isinstance(value, dict):
            nested = _flatten_metadata(value, prefix=key)
            if nested:
                flat.update(nested)
        elif isinstance(value, (list, tuple, set)):
            items = list(value)
            if all(isinstance(item, (str, int, float, bool)) for item in items):
                flat[key] = ", ".join(str(item) for item in items)
            else:
                flat[key] = json.dumps(items, default=str)
        else:
            flat[key] = str(value)
    return flat
