"""
Vector Store Service for Semantic Search

Provides vector storage and kNN similarity search using ChromaDB
with fallback to in-memory storage for development.
"""

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from numpy.linalg import norm

from backend.utils.exceptions import AppError

logger = logging.getLogger(__name__)

# Disable ChromaDB telemetry before importing chromadb so PostHog is never
# initialised, even on import.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Try to import ChromaDB, provide fallback
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    chromadb = None
    ChromaSettings = None
    logger.warning(
        "ChromaDB not installed. Using in-memory vector store. "
        "Install with: pip install chromadb"
    )


@dataclass
class RetrievalScope:
    """Tenant and document allow-list pushed down into vector store search."""

    owner_id: Optional[str] = None
    document_ids: Optional[Sequence[str]] = None


@dataclass
class SearchResult:
    """Result from a similarity search."""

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
class VectorDocument:
    """Document to be stored in vector database."""

    chunk_id: str
    document_id: str
    content: str
    embedding: List[float]
    metadata: Dict[str, Any]


class InMemoryVectorStore:
    """
    Simple in-memory vector store for development.
    Uses cosine similarity for search.
    """

    def __init__(self):
        self.documents: Dict[str, VectorDocument] = {}
        self.embeddings: Dict[str, List[float]] = {}

    def add_documents(self, documents: List[VectorDocument]) -> None:
        """Add documents to the store."""
        for doc in documents:
            self.documents[doc.chunk_id] = doc
            self.embeddings[doc.chunk_id] = doc.embedding

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        scope: Optional[RetrievalScope] = None,
    ) -> List[SearchResult]:
        """Search for similar documents."""
        if not self.documents or top_k <= 0:
            return []

        allowed_ids: Optional[set[str]] = None
        if scope is not None and scope.document_ids is not None:
            allowed_ids = set(scope.document_ids)
            if not allowed_ids:
                return []

        query_vec = np.array(query_embedding)
        scores = []

        for chunk_id, embedding in self.embeddings.items():
            doc = self.documents[chunk_id]

            if allowed_ids is not None and doc.document_id not in allowed_ids:
                continue

            if scope is not None and scope.owner_id is not None:
                chunk_owner = doc.metadata.get("owner_id")
                # Legacy ownerless chunks are permitted only when matched by an
                # explicit document_ids allow-list.
                if chunk_owner is None:
                    if allowed_ids is None:
                        continue
                elif chunk_owner != scope.owner_id:
                    continue

            # Apply filter if provided
            if filter_dict:
                match = all(doc.metadata.get(k) == v for k, v in filter_dict.items())
                if not match:
                    continue

            # Cosine similarity
            doc_vec = np.array(embedding)
            similarity = np.dot(query_vec, doc_vec) / (
                norm(query_vec) * norm(doc_vec) + 1e-10
            )
            scores.append((chunk_id, float(similarity)))

        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for chunk_id, score in scores[:top_k]:
            doc = self.documents[chunk_id]
            results.append(
                SearchResult(
                    document_id=doc.document_id,
                    chunk_id=doc.chunk_id,
                    content=doc.content,
                    score=score,
                    metadata=doc.metadata,
                )
            )

        return results

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all chunks for a document."""
        to_delete = [
            chunk_id
            for chunk_id, doc in self.documents.items()
            if doc.document_id == document_id
        ]

        for chunk_id in to_delete:
            del self.documents[chunk_id]
            del self.embeddings[chunk_id]

        return len(to_delete)

    def get_document_count(self) -> int:
        """Get total number of stored chunks."""
        return len(self.documents)

    def clear(self) -> None:
        """Clear all documents."""
        self.documents.clear()
        self.embeddings.clear()


#: Shown on the health page while stored vectors do not suit the active model.
OTHER_MODEL = (
    "Some documents were indexed with a different embedding model, so searches "
    "can miss them or rank them wrongly. Index those documents again."
)


class EmbeddingDimensionMismatch(AppError):
    """The stored vectors and the active embedding model differ in size."""

    def __init__(self, original_error: Optional[Exception] = None):
        super().__init__(
            "The search index was built with a different embedding model, so it "
            "cannot be searched or added to. Set EMBEDDING_MODEL back to the "
            "earlier model. To change models, move the vector store folder away, "
            "restart, and index the documents again.",
            status_code=503,
            original_error=original_error,
        )


class VectorStoreService:
    """
    Main service for vector storage and similarity search.

    Uses ChromaDB, or an in-memory store when chromadb is not installed.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: Optional[str] = None,
        embedding_dimension: int = 384,
        embedding_model: Optional[str] = None,
        embedding_backend: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_dimension = embedding_dimension
        self.embedding_model = embedding_model
        self.embedding_backend = embedding_backend
        self.is_initialized = False

        self._client = None
        self._collection = None
        self._memory_store: Optional[InMemoryVectorStore] = None
        self._use_chromadb = CHROMADB_AVAILABLE
        #: Why search is unreliable, for the health page. ``None`` when it is not.
        self.degraded_reason: Optional[str] = None

    async def initialize(self) -> None:
        """Initialize the vector store.

        Raises:
            RuntimeError: if the stored index cannot be opened. An empty one in
                its place would hide every document, and lose new uploads at
                the next restart.
        """
        if self._use_chromadb:
            try:
                await self._initialize_chromadb()
            except Exception as exc:
                if not self.persist_directory:
                    raise
                raise RuntimeError(
                    "The vector store could not be opened at "
                    f"{Path(self.persist_directory).resolve()}: {exc}. Check that "
                    "the server can write to that folder. If the store is damaged, "
                    "restore the folder from a backup, or move the folder away, "
                    "restart, and index the documents again."
                ) from exc
        else:
            self._memory_store = InMemoryVectorStore()
            logger.info("VectorStoreService initialized with in-memory store")

        if not (self._use_chromadb and self.persist_directory):
            cause = (
                "VECTOR_STORE_PATH is empty"
                if self._use_chromadb
                else "chromadb is not installed"
            )
            self.degraded_reason = (
                f"The search index is lost at every restart, because {cause}."
            )
            logger.warning(self.degraded_reason)

        self.is_initialized = True

    async def _initialize_chromadb(self) -> None:
        """Initialize ChromaDB client and collection."""
        loop = asyncio.get_running_loop()
        client_settings = (
            ChromaSettings(anonymized_telemetry=False)
            if ChromaSettings is not None
            else None
        )

        if self.persist_directory:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            self._client = await loop.run_in_executor(
                None,
                lambda: chromadb.PersistentClient(
                    path=self.persist_directory,
                    settings=client_settings,
                ),
            )
        else:
            self._client = await loop.run_in_executor(
                None, lambda: chromadb.Client(settings=client_settings)
            )

        # No embedding_backend here: the model load that decides it may not
        # have finished yet. Each chunk records its own; see
        # warn_on_backend_mismatch.
        collection_metadata: Dict[str, Any] = {
            "hnsw:space": "cosine",
            "embedding_dimension": self.embedding_dimension,
        }
        if self.embedding_model:
            collection_metadata["embedding_model"] = self.embedding_model

        # Get or create collection
        self._collection = await loop.run_in_executor(
            None,
            lambda: self._client.get_or_create_collection(
                name=self.collection_name, metadata=collection_metadata
            ),
        )

        existing_meta = getattr(self._collection, "metadata", None) or {}
        existing_dim = existing_meta.get("embedding_dimension")
        # Advisory, so a failure here must not stop startup.
        try:
            if existing_dim is None:
                # Created before this was recorded, so measure a stored vector.
                sample = await loop.run_in_executor(
                    None,
                    lambda: self._collection.get(limit=1, include=["embeddings"]),
                )
                if sample["ids"]:
                    existing_dim = len(sample["embeddings"][0])
        except Exception as exc:
            logger.warning(
                "Could not inspect ChromaDB collection '%s': %s",
                self.collection_name,
                exc,
            )
        existing_model = existing_meta.get("embedding_model")
        if existing_dim is not None and int(existing_dim) != self.embedding_dimension:
            logger.warning(
                "ChromaDB collection '%s' embedding_dimension mismatch: "
                "existing=%s, configured=%s. Re-index documents if incompatible.",
                self.collection_name,
                existing_dim,
                self.embedding_dimension,
            )
        if (
            existing_model
            and self.embedding_model
            and existing_model != self.embedding_model
        ):
            logger.warning(
                "ChromaDB collection '%s' embedding_model mismatch: "
                "existing=%s, configured=%s. Re-index documents if incompatible.",
                self.collection_name,
                existing_model,
                self.embedding_model,
            )

        logger.info(
            f"VectorStoreService initialized with ChromaDB "
            f"(collection: {self.collection_name})"
        )

    async def warn_on_backend_mismatch(self) -> None:
        """Set ``degraded_reason`` when stored vectors came from another model.

        Call once the active model is known, and again when documents are
        re-indexed. Chunks written before models were recorded cannot be
        judged, so they are not reported.
        """
        if not (self._use_chromadb and self._collection and self.persist_directory):
            return

        try:
            await self.check_dimension([1.0] * self.embedding_dimension)
            foreign = await self._run_in_chroma(
                lambda: self._collection.get(
                    where=self._from_another_model(), limit=1, include=[]
                )
            )
            reason = OTHER_MODEL if foreign["ids"] else None
        except EmbeddingDimensionMismatch as exc:
            reason = exc.message
        except Exception as exc:
            logger.warning("Could not check the stored vectors: %s", exc)
            reason = "The search index could not be checked. See the server log."

        if reason and reason != self.degraded_reason:
            logger.warning(
                "ChromaDB collection '%s' embedding_backend mismatch "
                "(active: %s, %s, dimension %s): %s",
                self.collection_name,
                self.embedding_backend,
                self.embedding_model,
                self.embedding_dimension,
                reason,
            )
        self.degraded_reason = reason

    def _from_another_model(self) -> Dict[str, Any]:
        """Match chunks whose scores mean nothing against the active model."""
        by_a_model = {"embedding_backend": "sentence-transformers"}
        if self.embedding_backend == "lexical-fallback":
            return by_a_model
        return {
            "$or": [
                {"embedding_backend": "lexical-fallback"},
                {
                    "$and": [
                        by_a_model,
                        {"embedding_model": {"$ne": self.embedding_model}},
                    ]
                },
            ]
        }

    async def check_dimension(self, embedding: List[float]) -> None:
        """Raise if this store cannot hold or search vectors of this size.

        Asks Chroma, which fixes the size with the first vector ever added and
        keeps it when the collection is emptied.

        Raises:
            EmbeddingDimensionMismatch: if the sizes differ.
        """
        if self._use_chromadb and self._collection:
            await self._run_in_chroma(
                lambda: self._collection.query(
                    query_embeddings=[embedding], n_results=1, include=[]
                )
            )

    async def _run_in_chroma(self, call: Callable[[], Any]) -> Any:
        """Run a blocking Chroma call, naming a vector of the wrong size."""
        try:
            return await asyncio.get_running_loop().run_in_executor(None, call)
        except Exception as exc:
            if "expecting embedding with dimension" in str(exc):
                raise EmbeddingDimensionMismatch(original_error=exc) from exc
            raise

    def _get_batch_size(self) -> int:
        """Return a safe Chroma batch size bounded by 500 and the client limit."""
        max_batch = 500
        if self._client is not None:
            get_max = getattr(self._client, "get_max_batch_size", None)
            if callable(get_max):
                try:
                    client_max = int(get_max())
                    if client_max > 0:
                        max_batch = min(500, client_max)
                except Exception:
                    max_batch = 500
        return max_batch

    def _stamp_provenance(self, doc: VectorDocument) -> Dict[str, Any]:
        """Ensure chunk metadata records embedding provenance and document_id."""
        meta = {**doc.metadata, "document_id": doc.document_id}
        meta.setdefault(
            "embedding_dimension",
            len(doc.embedding) if doc.embedding else self.embedding_dimension,
        )
        if self.embedding_model:
            meta.setdefault("embedding_model", self.embedding_model)
        if self.embedding_backend:
            meta.setdefault("embedding_backend", self.embedding_backend)
        return meta

    async def add_documents(self, documents: List[VectorDocument]) -> int:
        """
        Add documents to the vector store.

        Args:
            documents: List of VectorDocument objects

        Returns:
            Number of documents added
        """
        if not self.is_initialized:
            await self.initialize()

        if not documents:
            return 0

        if self._use_chromadb and self._collection:
            return await self._add_to_chromadb(documents)
        else:
            stamped = [
                VectorDocument(
                    chunk_id=doc.chunk_id,
                    document_id=doc.document_id,
                    content=doc.content,
                    embedding=doc.embedding,
                    metadata=self._stamp_provenance(doc),
                )
                for doc in documents
            ]
            self._memory_store.add_documents(stamped)
            return len(documents)

    async def _add_to_chromadb(self, documents: List[VectorDocument]) -> int:
        """Add documents to ChromaDB in bounded batches."""
        batch_size = self._get_batch_size()

        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            ids = [doc.chunk_id for doc in batch]
            embeddings = [doc.embedding for doc in batch]
            documents_text = [doc.content for doc in batch]
            metadatas = [self._stamp_provenance(doc) for doc in batch]

            await self._run_in_chroma(
                lambda ids=ids, embeddings=embeddings, documents_text=documents_text, metadatas=metadatas: (
                    self._collection.add(
                        ids=ids,
                        embeddings=embeddings,
                        documents=documents_text,
                        metadatas=metadatas,
                    )
                ),
            )

        return len(documents)

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        scope: Optional[RetrievalScope] = None,
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_dict: Optional metadata filter
            scope: Optional tenant/document scope pushed down into the store

        Returns:
            List of SearchResult objects
        """
        if not self.is_initialized:
            await self.initialize()

        if top_k <= 0:
            return []

        if (
            scope is not None
            and scope.document_ids is not None
            and len(scope.document_ids) == 0
        ):
            return []

        if self._use_chromadb and self._collection:
            return await self._search_chromadb(query_embedding, top_k, filter_dict, scope)
        else:
            return self._memory_store.search(query_embedding, top_k, filter_dict, scope)

    @staticmethod
    def _build_chromadb_where(
        filter_dict: Optional[Dict[str, Any]],
        scope: Optional[RetrievalScope],
    ) -> Optional[Dict[str, Any]]:
        """Build a normalized ChromaDB ``where`` filter."""
        clauses: List[Dict[str, Any]] = []

        if filter_dict:
            for key, value in filter_dict.items():
                if isinstance(value, dict):
                    clauses.append({key: value})
                else:
                    clauses.append({key: {"$eq": value}})

        if scope is not None:
            if scope.document_ids is not None:
                unique_ids = list(dict.fromkeys(scope.document_ids))
                if len(unique_ids) == 1:
                    clauses.append({"document_id": {"$eq": unique_ids[0]}})
                elif len(unique_ids) > 1:
                    clauses.append({"document_id": {"$in": unique_ids}})
            elif scope.owner_id is not None:
                clauses.append({"owner_id": {"$eq": scope.owner_id}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _compare_all(
        self, query: List[float], n_results: int, where: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Answer like ``collection.query``, by scoring every matching chunk."""
        # Vectors only: Chroma fails on the metadata of 32,767 chunks or more.
        found = self._collection.get(where=where, include=["embeddings"])
        if not found["ids"]:
            return {"ids": [[]]}
        vectors = np.asarray(found["embeddings"])
        scores = vectors @ np.asarray(query)
        scores /= norm(vectors, axis=1) * norm(query) + 1e-10
        best = {
            found["ids"][i]: 1 - float(scores[i]) for i in np.argsort(-scores)[:n_results]
        }
        rows = self._collection.get(ids=list(best), include=["documents", "metadatas"])
        # Chroma returns rows in its own order, without any deleted meanwhile.
        order = sorted(range(len(rows["ids"])), key=lambda i: best[rows["ids"][i]])
        return {
            "ids": [[rows["ids"][i] for i in order]],
            "distances": [[best[rows["ids"][i]] for i in order]],
            "documents": [[rows["documents"][i] for i in order]],
            "metadatas": [[rows["metadatas"][i] for i in order]],
        }

    async def _query_chromadb_batch(
        self,
        query_embedding: List[float],
        n_results: int,
        where_clause: Optional[Dict[str, Any]],
        owner_id: Optional[str],
        has_document_filter: bool,
    ) -> List[SearchResult]:
        loop = asyncio.get_running_loop()
        results = await self._run_in_chroma(
            lambda: self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            ),
        )
        if len(results["ids"][0]) < n_results:
            # Chroma's index can fail to reach a chunk that is unlike the many
            # around it. A short page means a small scope or such a miss.
            # ponytail: a full page can hide a miss too; that needs exact search
            # throughout, about 0.5 s for 5,000 chunks.
            try:
                results = await loop.run_in_executor(
                    None, self._compare_all, query_embedding, n_results, where_clause
                )
            except Exception as exc:
                logger.warning(
                    "Comparing every chunk failed, so this search can miss matches: %s",
                    exc,
                )

        search_results: List[SearchResult] = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance
                metadata = (
                    dict(results["metadatas"][0][i]) if results["metadatas"] else {}
                )
                chunk_owner = metadata.get("owner_id")
                if owner_id is not None:
                    if chunk_owner is not None and chunk_owner != owner_id:
                        continue
                    if not has_document_filter and chunk_owner != owner_id:
                        continue
                document_id = metadata.pop("document_id", "unknown")

                search_results.append(
                    SearchResult(
                        document_id=document_id,
                        chunk_id=chunk_id,
                        content=results["documents"][0][i]
                        if results["documents"]
                        else "",
                        score=score,
                        metadata=metadata,
                    )
                )
        return search_results

    async def _search_chromadb(
        self,
        query_embedding: List[float],
        top_k: int,
        filter_dict: Optional[Dict[str, Any]],
        scope: Optional[RetrievalScope] = None,
    ) -> List[SearchResult]:
        """Search in ChromaDB."""
        loop = asyncio.get_running_loop()

        count = await loop.run_in_executor(None, lambda: self._collection.count())
        if count == 0:
            return []

        n_results = min(top_k, max(1, count))
        owner_id = scope.owner_id if scope is not None else None
        unique_ids = (
            list(dict.fromkeys(scope.document_ids))
            if scope is not None and scope.document_ids is not None
            else None
        )

        if unique_ids is not None and len(unique_ids) > 500:
            combined: List[SearchResult] = []
            seen: set[str] = set()
            for start in range(0, len(unique_ids), 500):
                batch_scope = RetrievalScope(
                    owner_id=owner_id,
                    document_ids=unique_ids[start : start + 500],
                )
                where_clause = self._build_chromadb_where(filter_dict, batch_scope)
                batch_hits = await self._query_chromadb_batch(
                    query_embedding,
                    n_results,
                    where_clause,
                    owner_id,
                    has_document_filter=True,
                )
                for hit in batch_hits:
                    if hit.chunk_id not in seen:
                        seen.add(hit.chunk_id)
                        combined.append(hit)
            combined.sort(key=lambda item: item.score, reverse=True)
            return combined[:top_k]

        where_clause = self._build_chromadb_where(filter_dict, scope)
        return await self._query_chromadb_batch(
            query_embedding,
            n_results,
            where_clause,
            owner_id,
            has_document_filter=unique_ids is not None,
        )

    async def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks for a document.

        Args:
            document_id: ID of the document to delete

        Returns:
            Number of chunks deleted
        """
        if not self.is_initialized:
            return 0

        if self._use_chromadb and self._collection:
            loop = asyncio.get_running_loop()

            # Get existing chunks for this document
            existing = await loop.run_in_executor(
                None, lambda: self._collection.get(where={"document_id": document_id})
            )

            ids_to_delete = existing.get("ids") or []
            if ids_to_delete:
                batch_size = self._get_batch_size()
                for start in range(0, len(ids_to_delete), batch_size):
                    batch_ids = ids_to_delete[start : start + batch_size]
                    await loop.run_in_executor(
                        None,
                        lambda batch_ids=batch_ids: self._collection.delete(
                            ids=batch_ids
                        ),
                    )
                return len(ids_to_delete)
            return 0
        else:
            return self._memory_store.delete_by_document_id(document_id)

    async def stored_texts(self, document_id: str) -> Dict[str, str]:
        """Map each of a document's stored chunk ids to its text."""
        if self._use_chromadb and self._collection:
            found = await self._run_in_chroma(
                lambda: self._collection.get(
                    where={"document_id": document_id}, include=["documents"]
                )
            )
            return dict(zip(found["ids"], found["documents"], strict=True))
        return {
            chunk_id: doc.content
            for chunk_id, doc in self._memory_store.documents.items()
            if doc.document_id == document_id
        }

    async def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        if not self.is_initialized:
            return {"initialized": False}

        if self._use_chromadb and self._collection:
            loop = asyncio.get_event_loop()
            count = await loop.run_in_executor(None, lambda: self._collection.count())
            return {
                "initialized": True,
                "backend": "chromadb",
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
            }
        else:
            return {
                "initialized": True,
                "backend": "in_memory",
                "document_count": self._memory_store.get_document_count(),
            }

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self._memory_store:
            self._memory_store.clear()

        self._collection = None
        self._client = None
        self.is_initialized = False
        logger.info("VectorStoreService cleaned up")
