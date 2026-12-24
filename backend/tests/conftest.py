"""Shared pytest fixtures.

Every test runs against a real application instance with a throwaway SQLite
database, so tests exercise the same wiring production uses rather than a
parallel mock of it.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Optional

import pytest

# Configure the environment before anything imports the settings singleton.
os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("DEBUG", "true")
os.environ.setdefault("SECRET_KEY", "test-secret-key-not-used-in-production-abcdef123456")
os.environ.setdefault("REQUIRE_REAL_EMBEDDINGS", "false")
# A port where nothing answers. An Ollama on this machine would make the tests
# slow, and their results depend on its model.
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:9"
# Rate limits high enough that ordinary test traffic never trips them; the
# limiter has its own dedicated test that sets them low.
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "10000")
os.environ.setdefault("RATE_LIMIT_EXPENSIVE_PER_MINUTE", "10000")


@pytest.fixture(scope="session")
def workspace() -> Iterator[Path]:
    """An isolated directory for uploads and the database."""
    # ignore_cleanup_errors: on Windows an open file cannot be unlinked, so one
    # late handle would fail the run *after* the tests have already passed.
    with tempfile.TemporaryDirectory(
        prefix="roneira-tests-", ignore_cleanup_errors=True
    ) as directory:
        root = Path(directory)
        (root / "uploads").mkdir()
        (root / "processed").mkdir()

        os.environ["UPLOAD_DIRECTORY"] = str(root / "uploads")
        os.environ["PROCESSED_FILES_DIRECTORY"] = str(root / "processed")
        os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{root / 'test.db'}"
        os.environ["VECTOR_STORE_PATH"] = str(root / "old-index")

        from backend.core.config import reload_settings

        reload_settings()
        yield root


@pytest.fixture(scope="session")
def app(workspace: Path):
    """The FastAPI application, built after the environment is configured."""
    from backend.main import create_application

    return create_application()


@pytest.fixture(scope="session")
def client(app) -> Iterator:
    """A TestClient that runs the real startup and shutdown lifespan.

    The embedding model load is driven to completion before any test runs.
    Production defers it — the server accepts connections while it loads, and
    ``/api/health/ready`` returns 503 until it settles — but a session-scoped
    app whose load may or may not have finished makes every assertion about
    readiness depend on test ordering. Settling it here gives the steady state
    that nearly all tests are about; ``test_startup_latency.py`` reproduces the
    load window deliberately rather than relying on catching it.
    """
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        token = test_client.post(
            "/api/auth/token", data={"username": "demo", "password": "demo"}
        ).json()["access_token"]
        # A search is the shortest path through RetrievalService.ensure_ready,
        # which is what a real first request would also go through.
        test_client.post(
            "/api/search",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "settle the model load", "top_k": 1},
        )
        yield test_client


@pytest.fixture(scope="session")
def auth_token(client) -> str:
    """A valid bearer token for the built-in demo user."""
    response = client.post(
        "/api/auth/token", data={"username": "demo", "password": "demo"}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture(scope="session")
def auth_headers(auth_token: str) -> dict:
    """Authorization header for the demo user."""
    return {"Authorization": f"Bearer {auth_token}"}


@pytest.fixture(scope="session")
def admin_headers(client) -> dict:
    """Authorization header for the built-in admin user."""
    response = client.post(
        "/api/auth/token", data={"username": "admin", "password": "admin123"}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


class Library:
    """A document processor over its own database, without the web server."""

    def __init__(self, folder: Path, db, processor):
        self.folder = folder
        self.db = db
        self.processor = processor
        self.repository = processor.repository
        self.retrieval = processor.retrieval_service
        self.index = self.retrieval.vector_index

    async def add(
        self,
        document_id: str = "doc",
        text: str = "The zebra lease ends on 4 March 2027. Rent is 900 dollars.",
        owner_id: str = "owner",
    ) -> Path:
        """Upload and process one text file, returning its path."""
        path = self.folder / f"{document_id}.txt"
        path.write_text(text, encoding="utf-8")
        await self.repository.create(
            document_id=document_id,
            owner_id=owner_id,
            filename=path.name,
            size_bytes=path.stat().st_size,
            checksum="0",
            storage_path=str(path),
        )
        await self.processor.process_document(
            document_id=document_id,
            owner_id=owner_id,
            file_path=str(path),
            options={"enhance_with_ai": False},
            filename=path.name,
        )
        return path

    async def find(self, query: str, owner_id: Optional[str] = "owner", **options):
        """The ids of the documents that a search finds, best first."""
        options.setdefault("min_score", 0.01)
        found = await self.retrieval.retrieve(query, owner_id=owner_id, **options)
        return [result.document_id for result in found.results]


def _encoder(model_name: str, dimension: int):
    """A stand-in for a real model: texts that share words get close vectors.

    The numbers of two models have nothing to do with each other.
    """
    import numpy as np

    def one(text):
        vector = np.full(dimension, 1e-3)
        for word in text.lower().replace(".", " ").split():
            digest = hashlib.sha256(f"{model_name}:{word}".encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % dimension] += 1.0
        return vector

    def encode(texts, **_options):
        if isinstance(texts, str):
            return one(texts)
        return np.array([one(text) for text in texts])

    return encode


@pytest.fixture
def open_library(tmp_path):
    """Opens a ``Library`` in ``tmp_path``. Opening it again is a restart.

    ``model`` names an embedding model that "loads"; None is a server without one.
    """
    from backend.core.database import DatabaseManager
    from backend.repositories.document_repository import DocumentRepository
    from backend.services.document_processor import DocumentProcessorService
    from backend.services.local_llm_service import LocalLLMService
    from backend.services.reranking import Reranker
    from backend.services.retrieval_service import RetrievalService

    @asynccontextmanager
    async def opened(model: Optional[str] = None, dimension: int = 384):
        db = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path / 'library.db'}")
        await db.initialize()
        repository = DocumentRepository(db)
        retrieval = RetrievalService(repository)
        embedder = retrieval.embedding_service

        async def load():
            if model:
                embedder.model = SimpleNamespace(encode=_encoder(model, dimension))
                embedder.model_name = model
            embedder._dimension = dimension
            embedder.is_initialized = True

        embedder._load = load
        retrieval.reranker = Reranker(enabled=False)
        await retrieval.ensure_ready()
        processor = DocumentProcessorService(repository, retrieval, LocalLLMService())
        try:
            yield Library(tmp_path, db, processor)
        finally:
            await retrieval.cleanup()
            await db.close()

    return opened


@pytest.fixture
def sample_text_bytes() -> bytes:
    """A small text document with distinctive, searchable content."""
    return (
        "ACME Corporation Quarterly Report\n\n"
        "Revenue for the quarter was 4.2 million dollars, up 18 percent "
        "year over year. The engineering team shipped the Zephyr platform "
        "migration ahead of schedule.\n\n"
        "Action items: renew the Contoso support contract before March 31, "
        "and hire two additional platform engineers.\n"
    ).encode("utf-8")


def pdf_with_lines(lines: list[tuple[int, str]], size: int = 12) -> bytes:
    """A one-page PDF with each text at its distance from the page's bottom."""
    content = "".join(
        f"BT /F1 {size} Tf 72 {y} Td ({text}) Tj ET\n" for y, text in lines
    ).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_position = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode()
    return bytes(pdf)


@pytest.fixture
def minimal_pdf_bytes() -> bytes:
    """A structurally valid single-page PDF containing extractable text."""
    return pdf_with_lines([(700, "Zephyr platform migration report")], size=24)
