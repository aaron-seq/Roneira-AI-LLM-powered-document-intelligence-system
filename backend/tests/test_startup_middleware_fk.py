"""Regression tests for startup, middleware ordering, SQLite FK PRAGMA, and ORM cascade.

Covers:
- #58: Runtime SQLite PRAGMA foreign_keys=ON, .env default user passwords, engine disposal
- #60: Probe-exempt TrustedHostMiddleware & Docker 127.0.0.1 healthchecks
- #71: LIFO middleware ordering (429/400/OPTIONS headers) and fresh get_settings()
- #72: Single-worker enforcement in gunicorn.conf.py and /app/data in Dockerfile
- #81: lazy="raise" + passive_deletes=True on Document.chunks with SQLite FK cascade
"""

from __future__ import annotations

import asyncio
import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select, text
from sqlalchemy.exc import InvalidRequestError

from backend.core.config import Settings, reload_settings
from backend.core.database import DatabaseManager
from backend.core.models import Document, DocumentChunk
from backend.repositories.document_repository import DocumentRepository
from backend.services.auth_service import AuthService

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Point settings at an isolated tmp_path and restore the cache afterwards."""
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-for-middleware-checks-0123456789")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("UPLOAD_DIRECTORY", str(tmp_path / "uploads"))
    monkeypatch.setenv("PROCESSED_FILES_DIRECTORY", str(tmp_path / "processed"))
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vectors"))
    monkeypatch.setenv("REQUIRE_REAL_EMBEDDINGS", "false")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "10000")
    monkeypatch.setenv("RATE_LIMIT_EXPENSIVE_PER_MINUTE", "10000")
    reload_settings()
    yield tmp_path
    monkeypatch.undo()
    reload_settings()


class TestSQLiteForeignKeysPragma:
    @pytest.mark.asyncio
    async def test_foreign_keys_enabled_on_sessions_and_engine_even_without_auto_migrate(
        self, isolated_env, monkeypatch
    ):
        db_url = f"sqlite+aiosqlite:///{isolated_env / 'fk.db'}"
        setup_mgr = DatabaseManager(database_url=db_url)
        await setup_mgr.initialize()
        await setup_mgr.close()

        monkeypatch.setenv("DB_AUTO_MIGRATE", "false")
        reload_settings()

        manager = DatabaseManager(database_url=db_url)
        await manager.initialize()
        try:
            async with manager.get_session() as session:
                fk_session = (
                    await session.execute(text("PRAGMA foreign_keys"))
                ).scalar_one()
                assert fk_session == 1

            async with manager._require_engine().connect() as conn:
                fk_conn = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
                # Deleted text is overwritten, not just unlinked.
                assert (
                    await conn.execute(text("PRAGMA secure_delete"))
                ).scalar_one() == 1
                assert fk_conn == 1
        finally:
            await manager.close()


class TestAuthServiceDotenvPasswords:
    @pytest.mark.asyncio
    async def test_auth_service_honours_dotenv_passwords_without_os_environ(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("DEMO_USER_PASSWORD", raising=False)
        monkeypatch.delenv("ADMIN_USER_PASSWORD", raising=False)

        env_file = tmp_path / ".env"
        env_file.write_text(
            "DEMO_USER_PASSWORD=dotenv-demo-pw\nADMIN_USER_PASSWORD=dotenv-admin-pw\n",
            encoding="utf-8",
        )
        custom_settings = Settings(
            secret_key="x" * 48,
            _env_file=env_file,
        )
        monkeypatch.setattr(
            "backend.services.auth_service.get_settings",
            lambda: custom_settings,
        )

        auth = AuthService()
        demo_result = await auth.authenticate_user("demo", "dotenv-demo-pw")
        assert demo_result["username"] == "demo"

        admin_result = await auth.authenticate_user("admin", "dotenv-admin-pw")
        assert admin_result["username"] == "admin"

        with pytest.raises(ValueError):
            await auth.authenticate_user("demo", "demo")


class TestDocumentChunksLazyRaiseAndCascade:
    @pytest.mark.asyncio
    async def test_document_chunks_lazy_access_raises(self, isolated_env):
        manager = DatabaseManager(
            database_url=f"sqlite+aiosqlite:///{isolated_env / 'lazy.db'}"
        )
        await manager.initialize()
        repo = DocumentRepository(manager)
        try:
            await repo.create(
                document_id="doc-1",
                owner_id="user-1",
                filename="notes.txt",
                size_bytes=12,
                checksum="abc",
            )
            await repo.save_index(
                "doc-1",
                "user-1",
                [
                    {
                        "id": "doc-1:0",
                        "chunk_index": 0,
                        "content": "hello world",
                    }
                ],
            )

            doc = await repo.get("doc-1", owner_id="user-1")
            assert doc is not None
            with pytest.raises(InvalidRequestError):
                _ = doc.chunks
        finally:
            await manager.close()

    @pytest.mark.asyncio
    async def test_document_delete_cascades_chunks_via_sqlite_fk(self, isolated_env):
        manager = DatabaseManager(
            database_url=f"sqlite+aiosqlite:///{isolated_env / 'cascade.db'}"
        )
        await manager.initialize()
        repo = DocumentRepository(manager)
        try:
            await repo.create(
                document_id="doc-del",
                owner_id="user-1",
                filename="delete-me.txt",
                size_bytes=20,
                checksum="def",
            )
            await repo.save_index(
                "doc-del",
                "user-1",
                [
                    {
                        "id": "doc-del:0",
                        "chunk_index": 0,
                        "content": "chunk zero",
                    },
                    {
                        "id": "doc-del:1",
                        "chunk_index": 1,
                        "content": "chunk one",
                    },
                ],
            )

            assert await repo.delete("doc-del", owner_id="user-1") is True

            async with manager.get_session() as session:
                remaining_docs = (
                    (
                        await session.execute(
                            select(Document).where(Document.id == "doc-del")
                        )
                    )
                    .scalars()
                    .all()
                )
                remaining_chunks = (
                    (
                        await session.execute(
                            select(DocumentChunk).where(
                                DocumentChunk.document_id == "doc-del"
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                assert remaining_docs == []
                assert remaining_chunks == []
        finally:
            await manager.close()

    @pytest.mark.asyncio
    async def test_list_and_status_select_neither_extracted_text_nor_chunks(
        self, isolated_env
    ):
        from backend.services.document_processor import DocumentProcessorService

        manager = DatabaseManager(
            database_url=f"sqlite+aiosqlite:///{isolated_env / 'list.db'}"
        )
        await manager.initialize()
        repo = DocumentRepository(manager)
        try:
            await repo.create(
                document_id="doc-1",
                owner_id="user-1",
                filename="notes.txt",
                size_bytes=12,
                checksum="abc",
            )
            statements = []
            event.listen(
                manager._require_engine().sync_engine,
                "before_cursor_execute",
                lambda _conn, _cursor, sql, *_: statements.append(sql),
            )

            documents, total = await repo.list(owner_id="user-1")
            processor = DocumentProcessorService(repo, None, None)
            status = await processor.get_document_status("doc-1", owner_id="user-1")

            assert total == 1
            assert documents[0].to_status_dict() == status
            assert status["document_id"] == "doc-1"
            emitted = "\n".join(statements)
            assert "FROM documents" in emitted
            assert "extracted_text" not in emitted
            assert "document_chunks" not in emitted
        finally:
            await manager.close()


class TestMiddlewareOrderingAndTrustedHostProbes:
    def test_create_application_reads_fresh_settings(self, isolated_env, monkeypatch):
        from backend.main import create_application

        monkeypatch.setenv("APP_NAME", "Fresh App Name vNext")
        reload_settings()
        fresh_app = create_application()
        assert fresh_app.title == "Fresh App Name vNext"

    def test_probe_paths_bypass_trusted_host_while_api_paths_enforce_it(
        self, isolated_env, monkeypatch
    ):
        from backend.main import create_application

        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.setenv("ALLOWED_HOSTS", "api.example.com")
        monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "a-long-demo-password")
        monkeypatch.setenv("ADMIN_USER_PASSWORD", "a-long-admin-password")
        reload_settings()

        # What the image and Compose healthchecks send.
        headers = {"Host": "127.0.0.1:8000"}
        with TestClient(create_application()) as client:
            live = client.get("/api/health/live", headers=headers)
            assert live.status_code == 200

            for probe_path in (
                "/api/health",
                "/api/health/ready",
                "/api/metrics",
            ):
                resp = client.get(probe_path, headers=headers)
                assert resp.status_code != 400, (
                    f"probe {probe_path} should bypass TrustedHost, got {resp.status_code}"
                )

            for restricted_path in (
                "/api/",
                "/api/documents",
                "/api/health/",
                "/api/health/extra",
                "/api/health/../documents",
            ):
                resp = client.get(restricted_path, headers=headers)
                assert resp.status_code == 400, (
                    f"{restricted_path} should be rejected by TrustedHost, got {resp.status_code}"
                )

    def test_probe_exempt_trusted_host_rejects_raw_traversal_and_websockets(self):
        from backend.main import ProbeExemptTrustedHostMiddleware

        reached = []

        async def downstream(scope, receive, send):
            reached.append((scope["type"], scope.get("path")))
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [],
                }
            )
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = ProbeExemptTrustedHostMiddleware(
            downstream, allowed_hosts=["api.example.com"]
        )

        async def run_scope(scope_type: str, path: str, host: str):
            events = []

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                events.append(message)

            scope = {
                "type": scope_type,
                "asgi": {"version": "3.0"},
                "method": "GET",
                "scheme": "http" if scope_type == "http" else "ws",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"host", host.encode("ascii"))],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }
            await middleware(scope, receive, send)
            return events

        # Exact probe HTTP path bypasses TrustedHost
        events = asyncio.run(run_scope("http", "/api/health/live", "10.0.1.5:8000"))
        assert events[0]["status"] == 200

        # Raw traversal path, trailing slash, and websocket scopes MUST NOT bypass
        for scope_type, path in (
            ("http", "/api/health/../documents"),
            ("http", "/api/health/"),
            ("http", "/api/health/live/extra"),
            ("websocket", "/api/health/live"),
            ("websocket", "/api/ws/client1"),
        ):
            before = len(reached)
            events = asyncio.run(run_scope(scope_type, path, "evil.example"))
            assert len(reached) == before, f"{scope_type} {path} unexpectedly bypassed"
            assert events[0]["status"] == 400

    def test_429_400_and_options_carry_expected_headers_and_middleware_order(
        self, isolated_env, monkeypatch
    ):
        from backend.main import create_application

        monkeypatch.setenv("ALLOWED_HOSTS", "api.example.com")
        monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")
        monkeypatch.setenv("DEMO_USER_PASSWORD", "a-long-demo-password")
        monkeypatch.setenv("ADMIN_USER_PASSWORD", "a-long-admin-password")
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
        monkeypatch.setenv("RATE_LIMIT_EXPENSIVE_PER_MINUTE", "1")
        reload_settings()

        app = create_application()
        middleware_names = [m.cls.__name__ for m in app.user_middleware]
        assert middleware_names == [
            "CorrelationIdMiddleware",
            "SecurityHeadersMiddleware",
            "MetricsMiddleware",
            "CORSMiddleware",
            "UnhandledErrorMiddleware",
            "ProbeExemptTrustedHostMiddleware",
            "RateLimitMiddleware",
            "RequestBodyLimitMiddleware",
        ]

        with TestClient(app) as client:

            def requests_counted(status: int) -> float:
                # The registry is process-wide, so callers compare deltas.
                return sum(
                    float(line.rsplit(" ", 1)[1])
                    for line in client.get("/api/metrics").text.splitlines()
                    if line.startswith("roneira_http_requests_total{")
                    and f'status="{status}"' in line
                )

            counted_400 = requests_counted(400)
            counted_429 = requests_counted(429)

            # OPTIONS preflight should get correlation, security, and CORS headers
            # without consuming the rate-limit budget.
            preflight = client.options(
                "/api/documents",
                headers={
                    "Host": "api.example.com",
                    "Origin": "https://app.example.com",
                    "Access-Control-Request-Method": "GET",
                    "X-Correlation-ID": "corr-options",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("X-Correlation-ID") == "corr-options"
            assert preflight.headers.get("X-Content-Type-Options") == "nosniff"
            assert (
                preflight.headers.get("Access-Control-Allow-Origin")
                == "https://app.example.com"
            )

            # Invalid Host -> 400 carrying correlation, security, and CORS headers
            bad_host = client.get(
                "/api/documents",
                headers={
                    "Host": "evil.example",
                    "Origin": "https://app.example.com",
                    "X-Correlation-ID": "corr-400",
                },
            )
            assert bad_host.status_code == 400
            assert bad_host.headers.get("X-Correlation-ID") == "corr-400"
            assert bad_host.headers.get("X-Content-Type-Options") == "nosniff"
            assert bad_host.headers.get("X-Frame-Options") == "DENY"
            assert (
                bad_host.headers.get("Access-Control-Allow-Origin")
                == "https://app.example.com"
            )
            # Without this a browser on another origin can't see how long to wait.
            assert "Retry-After" in bad_host.headers["Access-Control-Expose-Headers"]

            # First valid request consumes budget (401 unauth, still counted)
            first = client.get(
                "/api/documents",
                headers={
                    "Host": "api.example.com",
                    "Origin": "https://app.example.com",
                },
            )
            assert first.status_code == 401

            # Second valid request triggers 429 carrying correlation, security, and CORS
            limited = client.get(
                "/api/documents",
                headers={
                    "Host": "api.example.com",
                    "Origin": "https://app.example.com",
                    "X-Correlation-ID": "corr-429",
                },
            )
            assert limited.status_code == 429
            assert limited.headers.get("X-Correlation-ID") == "corr-429"
            assert limited.headers.get("X-Content-Type-Options") == "nosniff"
            assert limited.headers.get("X-Frame-Options") == "DENY"
            assert (
                limited.headers.get("Access-Control-Allow-Origin")
                == "https://app.example.com"
            )

            assert requests_counted(400) == counted_400 + 1
            assert requests_counted(429) == counted_429 + 1


class TestSingleWorkerAndDockerInfra:
    @pytest.mark.parametrize(
        "url",
        [
            "postgresql+asyncpg://user:pass@postgres:5432/roneira",
            "sqlite+aiosqlite:///./document_intelligence.db",
        ],
    )
    def test_gunicorn_conf_defaults_to_one_worker(self, monkeypatch, url):
        monkeypatch.delenv("WORKERS", raising=False)
        monkeypatch.setenv(
            "DATABASE_URL",
            url,
        )
        ns = runpy.run_path(str(_REPO_ROOT / "gunicorn.conf.py"))
        assert ns["workers"] == 1

    @pytest.mark.parametrize(
        "name", ["PORT", "WORKERS", "WORKER_TIMEOUT", "GRACEFUL_TIMEOUT", "KEEPALIVE"]
    )
    def test_gunicorn_conf_reads_an_empty_variable_as_unset(self, monkeypatch, name):
        monkeypatch.delenv(name, raising=False)
        expected = runpy.run_path(str(_REPO_ROOT / "gunicorn.conf.py"))
        monkeypatch.setenv(name, "")

        actual = runpy.run_path(str(_REPO_ROOT / "gunicorn.conf.py"))

        for setting in ("bind", "workers", "timeout", "graceful_timeout", "keepalive"):
            assert actual[setting] == expected[setting]

    def test_gunicorn_conf_rejects_multiple_workers(self, monkeypatch):
        monkeypatch.setenv("WORKERS", "2")
        with pytest.raises(RuntimeError, match="WORKERS"):
            runpy.run_path(str(_REPO_ROOT / "gunicorn.conf.py"))

    def test_dockerfile_and_compose_healthchecks_use_127_0_0_1_and_app_data(self):
        dockerfile = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        compose = (_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        compose_prod = (_REPO_ROOT / "docker-compose.production.yml").read_text(
            encoding="utf-8"
        )

        assert "/app/data" in dockerfile
        assert "http://127.0.0.1:8000/api/health/live" in dockerfile
        assert "http://localhost:8000" not in dockerfile

        assert "http://127.0.0.1:8000/api/health/live" in compose
        assert "http://localhost:8000" not in compose

        assert "http://127.0.0.1:8000/api/health/live" in compose_prod
        assert "http://localhost:8000" not in compose_prod
