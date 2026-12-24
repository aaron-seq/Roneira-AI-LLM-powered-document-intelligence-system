"""Vector search over the documents in the database.

A search compares the question with every chunk of the user's documents, so the
closest chunk is always found. The vectors stay in memory between searches.
Tested with 100,000 chunks for one user, which take about 150 MB.
"""

import asyncio
import logging
import math
import re
import unicodedata
import weakref
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import Row

from backend.repositories.document_repository import DocumentRepository
from backend.services.embedding_service import EmbeddingService
from backend.utils.exceptions import ProcessingError

logger = logging.getLogger(__name__)

#: Vectors to keep in memory. A search that needs more still works, but reads
#: some of them from the database each time.
CACHE_BYTES = 512 * 1024 * 1024

#: Texts to embed at once. A larger number makes other requests wait longer.
_EMBED_BATCH = 128

#: How often to search again when documents changed during the search.
_ATTEMPTS = 3

#: Raised, circled and "Nº" signs, and fractions. ``\w`` counts them as letters, but
#: they are not part of the word beside them. The last two stand for whole sentences.
_SIGNS = (
    r"\u00aa\u00b2\u00b3\u00b9\u00ba\u00bc-\u00be\u2070-\u2079\u2150-\u215f\u2189"
    r"\u2460-\u24ff\u2776-\u2793\u3200-\u33ff\ufdfa\ufdfb"
)
#: Accents, and the vowels of Hebrew, Arabic and the languages of India. ``\w`` does not
#: count them, but they are part of the word.
_MARKS = r"\u0300-\u036f\u0591-\u05c7\u0610-\u061a\u064b-\u0670\u0900-\u0963\u0966-\u0dff"
_LETTERS = rf"[^\W_{_SIGNS}]+(?:[{_MARKS}]+[^\W_{_SIGNS}]*)*"
_WORD = re.compile(rf"{_LETTERS}(?:(?<=[a-zA-Z0-9])[-_./](?=[a-zA-Z0-9]){_LETTERS})*")
#: Greek, Cyrillic, Arabic, Chinese and so on, with wide and Roman numerals.
_OTHER_SCRIPTS = (
    r"\u00b5\u0370-\u1dff\u1f00-\u1fff\u2100-\u218f\u2c80-\ud7ff\uf900-\ufaff"
    r"\ufb1d-\ufdff\ufe70-\ufefc\uff10-\uffdc"
)
_ACCENTED = r"\u00c0-\u024f\u1e00-\u1eff"
#: Where a new word begins without a space: "4月", "5.000đ".
_SCRIPT_CHANGE = re.compile(
    rf"[a-zA-Z0-9](?=[{_OTHER_SCRIPTS}])|[{_OTHER_SCRIPTS}](?=[a-zA-Z0-9])"
    rf"|[0-9](?=[{_ACCENTED}])|[{_ACCENTED}](?=[0-9])"
)


def tokenise(text: str) -> List[str]:
    """Words without capitals, keeping identifiers like INV-2025-1001 whole.

    The same word can be stored in different ways, for example with "ö" as one
    character or as two, or with one character for "fi".
    """
    if not text.isascii():
        text = _SCRIPT_CHANGE.sub(r"\g<0> ", unicodedata.normalize("NFC", text))
    words = "\n".join(_WORD.findall(text))
    # Only now, because it turns signs into letters.
    return unicodedata.normalize("NFKC", words).casefold().split()


@dataclass
class SearchResult:
    """A chunk that a search found."""

    document_id: str
    chunk_id: str
    content: str
    score: float
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


@dataclass
class _Matrix:
    """The vectors of one document, a row for each chunk."""

    document_id: str
    version: str
    rows: np.ndarray
    #: Only without a model: a number for each word, in rising order, and the
    #: row it is in. Hashed vectors are too coarse to tell which words a chunk has.
    words: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @property
    def size(self) -> int:
        return self.rows.nbytes + sum(part.nbytes for part in self.words or ())


class VectorIndex:
    """Embeds texts and finds the chunks closest to a question."""

    def __init__(self, repository: DocumentRepository, embeddings: EmbeddingService):
        self._repository = repository
        self._embeddings = embeddings
        #: Least recently used first.
        self._cache: "OrderedDict[str, _Matrix]" = OrderedDict()
        self._cached_bytes = 0
        #: One for each document being read. Weak, so a lock goes away with its
        #: last user.
        self._loading: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    @property
    def model(self) -> Optional[str]:
        """The model whose vectors can be compared, or None without a model."""
        return self._embeddings.model_name if self._embeddings.is_real else None

    async def embed(self, texts: Sequence[str]) -> np.ndarray:
        """One vector of length 1 for each text, as little-endian float32."""
        batches = []
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = list(texts[start : start + _EMBED_BATCH])
            if self._embeddings.is_real:
                results = await self._embeddings.embed_texts(batch)
                vectors = [result.embedding for result in results]
            else:
                vectors = await asyncio.to_thread(self._match_words, batch)
            rows = np.asarray(vectors, dtype="<f4")
            lengths = np.linalg.norm(rows, axis=1, keepdims=True)
            if not np.isfinite(lengths).all():
                raise ProcessingError("The embedding model returned invalid numbers.")
            batches.append(rows / np.where(lengths == 0, 1, lengths))
        return np.concatenate(batches)

    def _match_words(self, texts: List[str]) -> List[List[float]]:
        return [self._embeddings._generate_mock_embedding(text) for text in texts]

    async def search(
        self,
        query: str,
        *,
        owner_id: Optional[str],
        document_ids: Optional[Collection[str]] = None,
        top_k: int = 10,
        keywords: Collection[str] = (),
    ) -> List[SearchResult]:
        """The ``top_k`` chunks of this user's documents closest to ``query``.

        Without a model, chunks that contain one of the ``keywords`` come first.
        """
        results: List[SearchResult] = []
        for _ in range(_ATTEMPTS):
            matrices = await self._load(owner_id, document_ids)
            if not matrices:
                return []
            question = (await self.embed([query]))[0]
            best = await asyncio.to_thread(_closest, matrices, question, top_k, keywords)
            passages = {
                (row.DocumentChunk.document_id, row.DocumentChunk.chunk_index): row
                for row in await self._repository.get_passages(
                    [(matrix.document_id, index) for matrix, index, _ in best],
                    owner_id=owner_id,
                )
            }
            results = []
            for matrix, index, score in best:
                row = passages.get((matrix.document_id, index))
                # The score belongs to the text of this version only.
                if row and row.version == matrix.version:
                    results.append(self._result(row, score))
            if len(results) == len(best):
                break
        return results

    async def _load(
        self, owner_id: Optional[str], document_ids: Optional[Collection[str]]
    ) -> List[_Matrix]:
        """The vectors of the user's documents, from memory where up to date."""
        wanted = None if document_ids is None else set(document_ids)
        matrices = []
        for row in await self._repository.list_vectors(owner_id=owner_id):
            if wanted is not None and row.document_id not in wanted:
                continue
            if self.model and row.model != self.model:
                continue  # waits for embed_missing
            matrix = self._cached(row.document_id, row.version)
            if matrix is None:
                # So two searches do not read the same vectors.
                lock = self._loading.setdefault(row.document_id, asyncio.Lock())
                async with lock:
                    matrix = self._cached(
                        row.document_id, row.version
                    ) or await self._read(row.document_id)
            if matrix is not None:
                matrices.append(matrix)
        return matrices

    def _cached(self, document_id: str, version: str) -> Optional[_Matrix]:
        matrix = self._cache.get(document_id)
        if matrix is None or matrix.version != version:
            return None
        self._cache.move_to_end(document_id)
        return matrix

    async def _read(self, document_id: str) -> Optional[_Matrix]:
        """Read a document's vectors, or make them from its words without a model."""
        if self.model:
            row = await self._repository.get_embeddings(document_id)
            if row is None:
                return None
            rows = np.frombuffer(row.embeddings, dtype="<f4")
            rows = rows.reshape(-1, self._embeddings.dimension)
            matrix = _Matrix(document_id, row.version, rows)
        else:
            version, texts = await self._repository.get_chunk_texts(document_id)
            if version is None:
                return None
            matrix = _Matrix(
                document_id,
                version,
                await self.embed(texts),
                await asyncio.to_thread(_find_words, texts),
            )

        outdated = self._cache.pop(document_id, None)
        if outdated is not None:
            self._cached_bytes -= outdated.size
        self._cache[document_id] = matrix
        self._cached_bytes += matrix.size
        while self._cached_bytes > CACHE_BYTES:
            self._cached_bytes -= self._cache.popitem(last=False)[1].size
        return matrix

    def _result(self, row: Row, score: float) -> SearchResult:
        chunk = row.DocumentChunk
        metadata = {
            name: value
            for name, value in (row.doc_metadata or {}).items()
            if isinstance(value, (str, int, float))
        }
        metadata.update(row.client_metadata)
        # Last, so nothing that a client sent can take the place of these.
        metadata.update(
            filename=row.filename,
            owner_id=chunk.owner_id,
            chunk_index=chunk.chunk_index,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            page_number=chunk.page_number,
            embedding_model=self._embeddings.model_name,
            embedding_backend=self._embeddings.backend,
            embedding_dimension=self._embeddings.dimension,
        )
        metadata.pop("document_id", None)
        if chunk.page_number is None:
            del metadata["page_number"]
        return SearchResult(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            content=chunk.content,
            score=score,
            metadata=metadata,
        )

    async def embed_missing(self) -> bool:
        """Make the vectors that the current model has not made yet.

        For documents that were indexed by an earlier version, by another model
        or while no model could be loaded. Returns False if any of them failed.
        """
        model = self.model
        if model is None:
            return True
        waiting = await self._repository.list_unembedded(model)
        if not waiting:
            return True
        logger.info("Preparing %s document(s) for search with %s", len(waiting), model)
        failed = 0
        for document_id in waiting:
            try:
                version, texts = await self._repository.get_chunk_texts(document_id)
                if version is None:
                    continue
                rows = await self.embed(texts)
                await self._repository.save_embeddings(
                    document_id, version=version, model=model, embeddings=rows.tobytes()
                )
            except Exception:
                failed += 1
                logger.exception("Could not prepare document %s for search", document_id)
        logger.info(
            "Prepared %s document(s) for search, %s failed",
            len(waiting) - failed,
            failed,
        )
        return not failed

    async def count_waiting(
        self, owner_id: Optional[str], document_ids: Optional[Collection[str]] = None
    ) -> int:
        """How many of a user's documents a search cannot look into yet."""
        waiting = await self._repository.list_waiting(self.model, owner_id=owner_id)
        if document_ids is None:
            return len(waiting)
        return len(set(waiting) & set(document_ids))

    async def get_stats(self) -> Dict[str, Any]:
        """The size of the index, and how much of it cannot be searched yet."""
        chunks, waiting = await self._repository.index_totals(self.model)
        return {
            "initialized": True,
            "backend": "database",
            "document_count": chunks,
            "documents_waiting": waiting,
        }

    def clear(self) -> None:
        """Forget the vectors held in memory."""
        self._cache.clear()
        self._cached_bytes = 0


def _numbers(words: Collection[str]) -> np.ndarray:
    return np.array([zlib.crc32(word.encode()) for word in words], dtype=np.uint32)


def _find_words(texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """``_Matrix.words`` for these chunks."""
    found = [_numbers(set(tokenise(text))) for text in texts]
    numbers = np.concatenate(found)
    rows = np.repeat(np.arange(len(found), dtype=np.int32), [len(n) for n in found])
    order = np.argsort(numbers, kind="stable")
    return numbers[order], rows[order]


def _keyword_weights(matrices: List[_Matrix], keywords: Collection[str]) -> np.ndarray:
    """How much each chunk has of the keywords. A rare one counts for more."""
    wanted = np.unique(_numbers(keywords))
    places: List[List[np.ndarray]] = [[] for _ in wanted]
    total = 0
    for matrix in matrices:
        if matrix.words is not None:
            numbers, rows = matrix.words
            first = np.searchsorted(numbers, wanted, side="left")
            last = np.searchsorted(numbers, wanted, side="right")
            for which in np.flatnonzero(first < last):
                places[which].append(total + rows[first[which] : last[which]])
        total += len(matrix.rows)
    weights = np.zeros(total)
    for chunks in filter(None, places):
        chunk = np.concatenate(chunks)
        weights[chunk] += math.log(1 + total / len(chunk))
    return weights


def _closest(
    matrices: List[_Matrix],
    question: np.ndarray,
    top_k: int,
    keywords: Collection[str] = (),
) -> List[Tuple[_Matrix, int, float]]:
    """The ``top_k`` chunks with the highest scores, best first.

    Chunks with a keyword are taken before chunks without one.
    """
    scores = np.concatenate([matrix.rows @ question for matrix in matrices])
    ends = np.cumsum([len(matrix.rows) for matrix in matrices])
    order = np.argsort(-scores, kind="stable")
    if keywords:
        weights = _keyword_weights(matrices, keywords)
        chosen = order[np.argsort(-weights[order], kind="stable")[:top_k]]
        order = chosen[np.argsort(-scores[chosen], kind="stable")]
    best = []
    for place in order[:top_k]:
        which = int(np.searchsorted(ends, place, side="right"))
        matrix = matrices[which]
        index = int(place - (ends[which] - len(matrix.rows)))
        best.append((matrix, index, float(scores[place])))
    return best
