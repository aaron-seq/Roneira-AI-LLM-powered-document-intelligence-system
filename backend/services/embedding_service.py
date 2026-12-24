"""
Embedding Service for Vector Representations

Provides text embedding generation using Sentence Transformers
with support for caching and batch processing.
"""

import asyncio
import hashlib
import importlib
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from backend.observability.metrics import get_metrics

logger = logging.getLogger(__name__)

#: Word-ish tokens for the lexical fallback vectorizer.
_TOKEN_PATTERN = re.compile(r"[^\W_]+")

#: ``True``/``False`` once the import has been attempted, ``None`` before.
#:
#: sentence-transformers is imported by the background load that starts with the
#: server, not at module scope: it pulls in torch and takes ~4s, during which
#: nothing would answer.
_SENTENCE_TRANSFORMERS_AVAILABLE: Optional[bool] = None
_SentenceTransformer: Any = None


#: Why the import failed, when it did. Carried out of the import so the
#: degraded state can say something more useful than "not installed".
_IMPORT_FAILURE: Optional[str] = None


def _load_sentence_transformers() -> bool:
    """Import sentence-transformers, reporting whether it is usable.

    Idempotent and cached: the answer cannot change within a process, and the
    import is far too expensive to retry per call.

    Catches ``Exception``, not just ``ImportError``. A broken installation
    raises other things — an ``OSError`` for a missing shared library, a
    ``RuntimeError`` from an incompatible transitive package — and torch is
    exactly the kind of dependency that does. This runs in a background task, so
    an escaping exception would leave the load unsettled and
    ``/api/health/ready`` at 503 for the life of the process, instead of falling
    back to keywords.
    """
    global _SENTENCE_TRANSFORMERS_AVAILABLE, _SentenceTransformer, _IMPORT_FAILURE

    if _SENTENCE_TRANSFORMERS_AVAILABLE is not None:
        return _SENTENCE_TRANSFORMERS_AVAILABLE

    try:
        module = importlib.import_module("sentence_transformers")
        _SentenceTransformer = module.SentenceTransformer
        _SENTENCE_TRANSFORMERS_AVAILABLE = True
    # Not ImportError: a blocked or missing shared library raises that too, and
    # telling its owner to install what is already installed helps nobody.
    except ModuleNotFoundError:
        _SENTENCE_TRANSFORMERS_AVAILABLE = False
        _IMPORT_FAILURE = (
            "sentence-transformers is not installed (pip install sentence-transformers)"
        )
        logger.warning("%s", _IMPORT_FAILURE)
    except Exception as exc:
        _SENTENCE_TRANSFORMERS_AVAILABLE = False
        _IMPORT_FAILURE = (
            "sentence-transformers is installed but could not be imported "
            f"({type(exc).__name__}, see the server log)"
        )
        # Loud, because this is a broken installation rather than an absent
        # one, and the difference matters to whoever has to fix it.
        logger.error("%s", _IMPORT_FAILURE, exc_info=True)
    return _SENTENCE_TRANSFORMERS_AVAILABLE


def _hub_answers(timeout: float = 3) -> bool:
    """Whether huggingface.co, or the mirror set in HF_ENDPOINT, hands out files.

    Asks for a file, because the front page can answer while the files do not. A
    mirror without this file answers 404, which is an answer too.
    """
    from huggingface_hub import constants
    from huggingface_hub.utils import get_session

    url = (
        f"{constants.ENDPOINT}/sentence-transformers/{EmbeddingService.DEFAULT_MODEL}"
        "/resolve/main/config.json"
    )
    try:
        status = get_session().head(url, timeout=timeout).status_code
    except Exception:
        return False
    # 429: the library would wait for minutes until it may ask again.
    return status < 500 and status != 429


def load_model(model_class: Any, name: str) -> Any:
    """Load a model, from the files on this machine if the hub does not answer.

    The library asks the hub for a newer version even when it has the files, and
    without a network it retries for minutes. It cannot simply use its files
    first: when some are missing, it can build a different model from the rest.

    Raises:
        Exception: when the model is not here and the hub does not answer.
    """
    if not _hub_answers():
        try:
            return model_class(name, local_files_only=True)
        except Exception as exc:
            logger.info("Could not load '%s' from this machine: %s", name, exc)
            # It may only be slow.
            if not _hub_answers(timeout=10):
                raise
    return model_class(name)


class EmbeddingModelUnavailable(RuntimeError):
    """Raised when a real embedding model is required but cannot be loaded."""


@dataclass
class EmbeddingResult:
    """Result of an embedding operation."""

    text: str
    embedding: List[float]
    model_name: str
    dimension: int
    text_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "embedding": self.embedding,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "text_hash": self.text_hash,
        }


class EmbeddingCache:
    """Simple in-memory cache for embeddings."""

    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self._cache: Dict[str, List[float]] = {}
        self._access_order: List[str] = []

    def _compute_hash(self, text: str, model_name: str) -> str:
        """Compute hash for cache key."""
        content = f"{model_name}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get(self, text: str, model_name: str) -> Optional[List[float]]:
        """Get embedding from cache."""
        key = self._compute_hash(text, model_name)
        get_metrics().record_cache_access("embedding", hit=key in self._cache)
        if key in self._cache:
            # Move to end of access order (LRU)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key]
        return None

    def set(self, text: str, model_name: str, embedding: List[float]) -> None:
        """Store embedding in cache."""
        key = self._compute_hash(text, model_name)

        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size and self._access_order:
            oldest_key = self._access_order.pop(0)
            self._cache.pop(oldest_key, None)

        self._cache[key] = embedding
        self._access_order.append(key)

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._access_order.clear()

    @property
    def size(self) -> int:
        return len(self._cache)


def load_failure(name: str, exc: Exception) -> str:
    """Log why a model did not load. Returns a reason that health may show.

    The error itself can hold paths and addresses of the server.
    """
    logger.error("Could not load '%s': %s: %s", name, type(exc).__name__, exc)
    return f"could not load '{name}' ({type(exc).__name__}, see the server log)"


class EmbeddingService:
    """
    Main service for generating text embeddings.

    Supports multiple embedding models and provides caching
    for improved performance.
    """

    # Popular embedding models with their dimensions
    SUPPORTED_MODELS = {
        "all-MiniLM-L6-v2": 384,
        "all-mpnet-base-v2": 768,
        "paraphrase-MiniLM-L3-v2": 384,
        "multi-qa-MiniLM-L6-cos-v1": 384,
        "all-distilroberta-v1": 768,
    }

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_size: int = 10000,
        use_cache: bool = True,
        require_real_model: bool = False,
    ):
        self.model_name = model_name or self.DEFAULT_MODEL
        self.use_cache = use_cache
        self.cache = EmbeddingCache(max_size=cache_size) if use_cache else None
        self.model: Any = None
        self.is_initialized = False
        self._dimension: Optional[int] = None
        #: When True, initialization raises instead of degrading to the
        #: deterministic fallback, which matches shared words but not meaning.
        self.require_real_model = require_real_model
        self._degraded_reason: Optional[str] = None
        #: Serialises loading. Startup kicks the load off in the background so
        #: the server can accept connections immediately, which means a request
        #: can arrive mid-load; without this, each one would start its own copy
        #: of the ~4s sentence-transformers import and ~90MB model download.
        self._load_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Load the embedding model.

        Idempotent, and safe to call concurrently: callers that arrive while a
        load is in flight wait for that load rather than starting another.

        Raises:
            EmbeddingModelUnavailable: if the model cannot be loaded and
                ``require_real_model`` is set.
        """
        async with self._load_lock:
            if self.is_initialized:
                return
            await self._load()

    async def _load(self) -> None:
        """Load the model, or record why it could not be loaded."""
        loop = asyncio.get_running_loop()

        # The import itself takes ~4s (torch, transformers), so it runs in an
        # executor too rather than stalling the event loop that is now already
        # serving requests.
        if not await loop.run_in_executor(None, _load_sentence_transformers):
            self._degrade(
                _IMPORT_FAILURE
                or "sentence-transformers is not installed "
                "(pip install sentence-transformers)"
            )
            return

        try:
            # Load in an executor: model loading is CPU-bound and would
            # otherwise stall the event loop for seconds.
            self.model = await loop.run_in_executor(
                None, load_model, _SentenceTransformer, self.model_name
            )
            # Renamed in sentence-transformers 6.0; the old name still works
            # but warns. Fall back so a 2.x/3.x install keeps loading.
            measure = getattr(
                self.model,
                "get_embedding_dimension",
                self.model.get_sentence_embedding_dimension,
            )
            self._dimension = measure()
            self.is_initialized = True
            self._degraded_reason = None
            logger.info(
                "EmbeddingService initialized with model '%s' (dimension: %s)",
                self.model_name,
                self._dimension,
            )
        except Exception as exc:
            self._degrade(load_failure(self.model_name, exc))

    def _degrade(self, reason: str) -> None:
        """Enter (or refuse to enter) the deterministic fallback mode."""
        if self.require_real_model:
            raise EmbeddingModelUnavailable(
                f"Semantic embeddings are required but unavailable: {reason}. "
                "Install the model, or set REQUIRE_REAL_EMBEDDINGS=false to "
                "fall back to keyword-only lexical matching."
            )

        self._degraded_reason = reason
        self._dimension = self.SUPPORTED_MODELS.get(self.model_name, 384)
        self.is_initialized = True
        logger.warning(
            "EmbeddingService is using the LEXICAL FALLBACK (%s). Search will "
            "match on keywords only; paraphrases and synonyms will not be "
            "found. Install sentence-transformers for semantic search.",
            reason,
        )

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self._dimension or self.SUPPORTED_MODELS.get(self.model_name, 384)

    @property
    def is_real(self) -> bool:
        """True when embeddings come from an actual model."""
        return self.model is not None

    @property
    def backend(self) -> str:
        """Identifier for the active embedding backend."""
        return "sentence-transformers" if self.is_real else "lexical-fallback"

    @property
    def degraded_reason(self) -> Optional[str]:
        """Why the fallback is active, or ``None`` when embeddings are real."""
        return self._degraded_reason

    async def embed_text(self, text: str) -> EmbeddingResult:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult with the embedding vector
        """
        if not self.is_initialized:
            await self.initialize()

        # Check cache first
        if self.use_cache and self.cache:
            cached = self.cache.get(text, self.model_name)
            if cached is not None:
                return EmbeddingResult(
                    text=text,
                    embedding=cached,
                    model_name=self.model_name,
                    dimension=len(cached),
                    text_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                )

        # Generate embedding
        embedding = await self._generate_embedding(text)

        # Cache result
        if self.use_cache and self.cache:
            self.cache.set(text, self.model_name, embedding)

        return EmbeddingResult(
            text=text,
            embedding=embedding,
            model_name=self.model_name,
            dimension=len(embedding),
            text_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
        )

    async def embed_texts(
        self, texts: List[str], batch_size: int = 32
    ) -> List[EmbeddingResult]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing

        Returns:
            List of EmbeddingResult objects
        """
        if not self.is_initialized:
            await self.initialize()

        results = []
        texts_to_embed = []
        text_indices = []

        # Check cache for each text
        for i, text in enumerate(texts):
            if self.use_cache and self.cache:
                cached = self.cache.get(text, self.model_name)
                if cached is not None:
                    results.append(
                        (
                            i,
                            EmbeddingResult(
                                text=text,
                                embedding=cached,
                                model_name=self.model_name,
                                dimension=len(cached),
                                text_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                            ),
                        )
                    )
                    continue

            texts_to_embed.append(text)
            text_indices.append(i)

        # Batch embed remaining texts
        if texts_to_embed:
            embeddings = await self._generate_embeddings_batch(texts_to_embed, batch_size)

            for text, embedding, idx in zip(
                texts_to_embed, embeddings, text_indices, strict=True
            ):
                # Cache result
                if self.use_cache and self.cache:
                    self.cache.set(text, self.model_name, embedding)

                results.append(
                    (
                        idx,
                        EmbeddingResult(
                            text=text,
                            embedding=embedding,
                            model_name=self.model_name,
                            dimension=len(embedding),
                            text_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                        ),
                    )
                )

        # Sort by original index and extract results
        results.sort(key=lambda x: x[0])
        return [r[1] for r in results]

    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for single text."""
        if self.model is None:
            # Mock embedding for development
            return self._generate_mock_embedding(text)

        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, lambda: self.model.encode(text, convert_to_numpy=True)
        )
        return embedding.tolist()

    async def _generate_embeddings_batch(
        self, texts: List[str], batch_size: int
    ) -> List[List[float]]:
        """Generate embeddings for batch of texts."""
        if self.model is None:
            # Mock embeddings for development
            return [self._generate_mock_embedding(t) for t in texts]

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
        )
        return [e.tolist() for e in embeddings]

    def _generate_mock_embedding(self, text: str) -> List[float]:
        """Lexical fallback vector, used when no embedding model is loaded.

        This is the hashing trick: tokens are hashed into the vector's
        dimensions with sub-linear term frequency weighting, then L2
        normalised. The result supports genuine **keyword** matching — a query
        sharing words with a chunk scores highly — but carries no semantic
        understanding, so paraphrases and synonyms will not match.

        Why not random vectors: the original implementation tiled 32 hash bytes
        across every dimension, so unrelated texts correlated arbitrarily and
        search returned noise. Pure pseudo-random vectors are no better —
        cosine similarity between them is ~0, so nothing is ever retrieved.
        A hashed bag-of-words keeps local development and CI meaningful without
        a multi-gigabyte model download, while still being reported honestly as
        a non-semantic backend.
        """
        dimension = self.dimension
        vector = [0.0] * dimension

        tokens = _TOKEN_PATTERN.findall(text.lower())
        if not tokens:
            return vector

        counts: Dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1

        for token, count in counts.items():
            # Not a security primitive: sha1 is used here purely to spread tokens
            # deterministically across the vector's dimensions.
            digest = hashlib.sha1(token.encode("utf-8"), usedforsecurity=False).digest()
            index = int.from_bytes(digest[:4], "big") % dimension
            # Sign bit from a different digest byte spreads collisions in both
            # directions instead of letting them always accumulate.
            sign = 1.0 if digest[4] & 1 else -1.0
            # Sub-linear scaling: a word repeated 20 times is not 20x as
            # important as one appearing once.
            vector[index] += sign * (1.0 + math.log(count))

        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude == 0.0:
            return vector
        return [value / magnitude for value in vector]

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get embedding backend and cache statistics."""
        stats: Dict[str, Any] = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "backend": self.backend,
            "embeddings_are_real": self.is_real,
            "caching_enabled": bool(self.cache),
        }
        if self._degraded_reason:
            stats["degraded_reason"] = self._degraded_reason
        if self.cache:
            stats["cache_size"] = self.cache.size
            stats["max_cache_size"] = self.cache.max_size
        return stats

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self.cache:
            self.cache.clear()
        self.model = None
        self.is_initialized = False
        logger.info("EmbeddingService cleaned up")
