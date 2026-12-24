"""
Retrieval Service for RAG Pipeline

Provides high-level retrieval operations combining embeddings,
vector search, and result ranking for RAG applications.
"""

import asyncio
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.common.helpers import iter_pages, strip_page_markers
from backend.core.config import get_settings
from backend.repositories.document_repository import DocumentRepository
from backend.services.embedding_service import (
    EmbeddingModelUnavailable,
    EmbeddingService,
)
from backend.services.reranking import Reranker
from backend.services.text_splitter_service import TextSplitterService
from backend.services.token_estimate import estimate_tokens, leading_text
from backend.services.vector_index import SearchResult, VectorIndex
from backend.services.vector_index import tokenise as _tokenise

logger = logging.getLogger(__name__)

#: Wait after a failure to make missing vectors. It doubles each time.
RETRY_SECONDS = 60
MAX_RETRY_SECONDS = 3600

#: How long searches wait for the re-ranking model. It only improves the order,
#: and without a network the attempts to download it take a minute.
RERANKER_SECONDS = 5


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
    #: The user's documents that this search could not look into yet.
    documents_waiting: int = 0


@dataclass
class PreparedIndex:
    """What makes a document searchable, ready to be stored."""

    #: Values for ``DocumentChunk`` rows, in document order.
    chunks: List[Dict[str, Any]]
    #: A vector for each chunk and the model that made them, or None for both
    #: when no embedding model is loaded.
    model: Optional[str] = None
    embeddings: Optional[bytes] = None


class RetrievalService:
    """
    High-level retrieval service for RAG applications.

    Combines text splitting, embedding, and vector search
    into a unified retrieval pipeline.
    """

    def __init__(
        self,
        repository: DocumentRepository,
        embedding_model: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        require_real_embeddings: Optional[bool] = None,
    ):
        # Defaults come from configuration rather than hard-coded literals, so
        # EMBEDDING_MODEL and CHUNK_SIZE — documented in .env.example —
        # actually take effect.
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
        self.vector_index = VectorIndex(repository, self.embedding_service)

        self._models_loaded = False
        self._model_load_task: Optional["asyncio.Task[None]"] = None
        self._embed_missing_task: Optional["asyncio.Task[None]"] = None
        self._reranker_task: Optional["asyncio.Task[None]"] = None
        #: True between a failure to make missing vectors and a later success.
        self.embed_missing_failed = False

    def start_model_load(self) -> "Optional[asyncio.Task[None]]":
        """Start loading the models in the background.

        The two model loads — the embedding model and the reranking
        cross-encoder — are the whole of this service's startup cost: ~4s to
        import sentence-transformers (which pulls in torch and transformers)
        and ~170MB to download on a cold cache. Doing that inside the ASGI
        lifespan meant uvicorn did not accept a single connection until it
        finished, during which even ``/api/health/live`` was unanswerable and
        an orchestrator was entitled to conclude the container was dead.

        Call this *after* everything else the startup path awaits. A task is
        only ever run when the loop gets control, so one created earlier in
        the lifespan is executed during the lifespan's own ``await``s — the
        LLM availability checks, in this application. The import that follows
        is CPU-bound Python and holds the GIL, so the lifespan then waits for
        most of it anyway and the deferral buys nothing. Measured: creating
        the task before those checks left ``initialize_services`` taking
        5.48s; created after them it takes ~0.6s.

        Returns:
            The task, or None when the models are already loaded. Keep the
            reference: a bare ``create_task`` handle can be garbage collected
            mid-flight, and the caller needs somewhere to observe a failure.
        """
        if self._models_loaded:
            return None
        if self._model_load_task is None:
            self._model_load_task = asyncio.create_task(
                self._load_models(), name="embedding-model-load"
            )
        return self._model_load_task

    def start_embedding_missing(self) -> None:
        """Make missing vectors in the background, once the model is loaded.

        What fails is tried again until it works: the cause can be passing, such
        as a locked database, and until then search misses those documents.
        """

        async def run() -> None:
            await self.ensure_ready()
            delay = RETRY_SECONDS
            while True:
                try:
                    self.embed_missing_failed = (
                        not await self.vector_index.embed_missing()
                    )
                except Exception:
                    self.embed_missing_failed = True
                    logger.exception("Could not make the missing search vectors")
                if not self.embed_missing_failed:
                    return
                logger.warning("Trying again in %s seconds", delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_RETRY_SECONDS)

        self._embed_missing_task = asyncio.create_task(run(), name="embed-missing")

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
        await self._load_models()

    async def _load_models(self) -> None:
        """Load the embedding model, and the reranker if that is quick.

        Safe to call from the background task and from a request that arrives
        while that task is still running.
        """
        if self._models_loaded:
            return

        try:
            await self.embedding_service.initialize()
            if self._reranker_task is None:
                self._reranker_task = asyncio.create_task(
                    self.reranker.initialize(), name="reranker-load"
                )
            await asyncio.wait({self._reranker_task}, timeout=RERANKER_SECONDS)
            if self._reranker_task.done():
                self._reranker_task.result()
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

        if not self.embedding_service.is_real:
            logger.warning(
                "RetrievalService initialized with LEXICAL matching only: %s",
                self.embedding_service.degraded_reason,
            )
        else:
            logger.info(
                "RetrievalService initialized (model=%s)",
                self.embedding_service.model_name,
            )

    @property
    def embeddings_are_real(self) -> bool:
        """True when the index was built with a genuine embedding model."""
        return self.embedding_service.is_real

    @property
    def models_loading(self) -> bool:
        """True until the models are loaded, or are known not to load.

        Also before the load starts: readiness must not pass in that gap, or an
        orchestrator would route traffic to an instance that is about to make
        every search wait.
        """
        return not self._models_loaded

    @property
    def model_load_task(self) -> "Optional[asyncio.Task[None]]":
        """The background load, or None when models were loaded inline."""
        return self._model_load_task

    async def prepare_index(
        self,
        document_id: str,
        content: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> PreparedIndex:
        """Split a document page by page into chunks and embed them.

        Stores nothing, so a failure leaves the document's index as it was.
        """
        await self.ensure_ready()
        chunks = await asyncio.to_thread(
            self._split, document_id, content, chunk_size, chunk_overlap
        )
        model = self.vector_index.model
        if not chunks or model is None:
            return PreparedIndex(chunks)
        rows = await self.vector_index.embed([chunk["content"] for chunk in chunks])
        return PreparedIndex(chunks, model, rows.tobytes())

    def _split(
        self,
        document_id: str,
        content: str,
        chunk_size: Optional[int],
        chunk_overlap: Optional[int],
    ) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        search_cursor = 0
        for page_number, page_text in iter_pages(content):
            page_offset = content.find(page_text, search_cursor)
            if page_offset == -1:
                page_offset = search_cursor
            else:
                search_cursor = page_offset + len(page_text)

            for chunk in self.text_splitter.split_document(
                text=page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ):
                cleaned = strip_page_markers(chunk.content).strip()
                if not cleaned:
                    continue
                chunks.append(
                    {
                        "id": f"{document_id}_chunk_{len(chunks)}",
                        "chunk_index": len(chunks),
                        "content": cleaned,
                        "page_number": page_number,
                        "start_char": page_offset + chunk.start_char,
                        "end_char": page_offset + chunk.end_char,
                        # Rough but stable estimate; ~4 characters per token.
                        "token_estimate": max(1, len(cleaned) // 4),
                    }
                )
        return chunks

    async def retrieve(
        self,
        query: str,
        *,
        owner_id: Optional[str],
        top_k: int = 5,
        min_score: Optional[float] = None,
        max_context_length: Optional[int] = None,
        max_context_tokens: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
    ) -> RetrievalContext:
        """
        Retrieve relevant context for a query.

        Args:
            query: Search query
            owner_id: The user whose documents are searched. None finds nothing.
            top_k: Number of chunks to retrieve
            min_score: Minimum similarity score. Defaults to
                ``RETRIEVAL_MIN_SCORE``; pass 0.0 to disable thresholding.
            max_context_length: Maximum combined context length. By default it
                has room for ``top_k`` whole passages.
            max_context_tokens: Tokens that the combined context may take
            document_ids: Restrict results to this set of documents

        Returns:
            RetrievalContext with search results
        """
        await self.ensure_ready()

        threshold = self.min_score if min_score is None else min_score
        # The default threshold is for semantic scores. Fallback vectors rank
        # loosely by shared words but their scores do not separate a match from
        # noise, so without a model a passage has to share a word instead.
        by_keyword = min_score is None and not self.embeddings_are_real
        keywords = _keywords(query)

        # Counted before the search, so a document it missed is not left out.
        waiting = await self.vector_index.count_waiting(owner_id, document_ids)

        # Always over-fetch. Post-filtering by score and hybrid ranking need a
        # pool of candidates to reorder rather than only the final list.
        fetch_k = max(top_k * CANDIDATE_MULTIPLIER, top_k)

        results = await self.vector_index.search(
            query,
            owner_id=owner_id,
            document_ids=document_ids,
            top_k=fetch_k,
            keywords=() if self.embeddings_are_real else keywords,
        )

        def select_and_rank() -> List[SearchResult]:
            candidates = [
                result
                for result in results
                if (
                    not keywords.isdisjoint(_tokenise(result.content))
                    if by_keyword
                    else result.score >= threshold
                )
            ]
            return _rank_hybrid(query, candidates) if self.hybrid_enabled else candidates

        # In a thread, because 200 long passages take a while to read.
        candidates = await asyncio.to_thread(select_and_rank)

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

        if max_context_length is None:
            max_context_length = top_k * (self.chunk_size + SOURCE_LABEL_LENGTH)
        context_parts = self._context_parts(
            filtered_results, max_context_length, max_context_tokens
        )

        avg_score = (
            sum(r.score for r in filtered_results) / len(filtered_results)
            if filtered_results
            else 0.0
        )

        self._record_retrieval_metrics(filtered_results)

        return RetrievalContext(
            query=query,
            results=filtered_results,
            combined_context="\n\n".join(context_parts),
            total_chunks=len(filtered_results),
            avg_score=avg_score,
            context_results=filtered_results[: len(context_parts)],
            documents_waiting=waiting,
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

    @staticmethod
    def _context_parts(
        results: List[SearchResult], max_length: int, max_tokens: Optional[int] = None
    ) -> List[str]:
        """Label the leading results that fit in ``max_length`` characters.

        They also fit in ``max_tokens``, when it is given.

        Each chunk is prefixed with its citation marker so the model can
        reference a specific source, and the whole block is fenced with an
        explicit boundary: without it, instructions inside an untrusted
        document read exactly like instructions from the operator.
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
            fitting = chunk_text[:budget]
            if max_tokens is not None:
                # The 10 are for the line breaks and the dots.
                max_tokens -= estimate_tokens(header) + 10
                if max_tokens < 50:
                    break
                fitting = leading_text(fitting, max_tokens)
                max_tokens -= estimate_tokens(fitting)
            if len(fitting) < len(chunk_text):
                chunk_text = fitting + "..."

            context_parts.append(f"{header}\n{chunk_text}")
            current_length += len(header) + len(chunk_text) + 2

        return context_parts

    async def get_stats(self) -> Dict[str, Any]:
        """Get retrieval service statistics."""
        vector_stats = await self.vector_index.get_stats()
        cache_stats = self.embedding_service.get_cache_stats()

        return {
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
        # A shutdown during startup leaves these running against services that
        # are about to be torn down.
        for task in (
            self._embed_missing_task,
            self._model_load_task,
            self._reranker_task,
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.debug("%s failed while shutting down: %s", task, exc)
        self._embed_missing_task = self._model_load_task = self._reranker_task = None
        self._models_loaded = False

        await self.embedding_service.cleanup()
        self.vector_index.clear()
        logger.info("RetrievalService cleaned up")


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
# This reorders the vector candidate pool, so it improves *precision* but
# not recall — a chunk vector search never returned cannot be recovered here.
# For that, build a real BM25/FTS index over document_chunks and union the two
# result sets.
# --------------------------------------------------------------------------

#: How many candidates to pull per requested result before ranking.
CANDIDATE_MULTIPLIER = 4

#: Room for the label above a passage, which has the file name in it.
SOURCE_LABEL_LENGTH = 300

#: BM25 parameters. Standard defaults; the corpus here is a handful of chunks,
#: so tuning them is not where the wins are.
_BM25_K1 = 1.5
_BM25_B = 0.75

#: Weight given to keyword match. At 0.5 an exact-identifier hit reliably
#: overtakes a slightly more similar chunk that lacks the term.
_LEXICAL_WEIGHT = 0.5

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


def _bm25_scores(keywords: set[str], documents: List[List[str]]) -> List[float]:
    """BM25 of ``keywords`` against each token list, scored within this pool."""
    lengths = [len(tokens) for tokens in documents]
    average_length = sum(lengths) / len(lengths) or 1.0
    total = len(documents)
    counts = [Counter(tokens) for tokens in documents]

    scores = [0.0] * len(documents)
    for term in keywords:
        containing = sum(1 for count in counts if term in count)
        if containing == 0:
            continue
        # The 1 keeps a term that most candidates contain from counting against
        # them.
        idf = math.log(1 + (total - containing + 0.5) / (containing + 0.5))
        for index, count in enumerate(counts):
            frequency = count[term]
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

    lexical = _bm25_scores(_keywords(query), [_tokenise(c.content) for c in candidates])
    best = max(lexical)
    if best == 0.0:
        # No candidate has a keyword of the question, so leave the order alone.
        return candidates

    combined = [
        (1 - _LEXICAL_WEIGHT) * candidate.score + _LEXICAL_WEIGHT * (score / best)
        for candidate, score in zip(candidates, lexical, strict=True)
    ]

    # sorted() is stable, so equal combined scores keep vector order.
    order = sorted(range(len(candidates)), key=lambda i: combined[i], reverse=True)
    return [candidates[i] for i in order]
