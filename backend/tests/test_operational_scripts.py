"""The command-line helpers and the documented purge command.

These are what an operator runs by hand, so a failure here is read by a person:
it has to say what happened, and it must not look like success.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from types import ModuleType

import httpx
import pytest

from backend.core.config import reload_settings
from backend.core.database import DatabaseManager

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    """Import ``scripts/<name>.py``, which is not part of a package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Server:
    """Answers with the given responses in turn, repeating the last one."""

    def __init__(self, *responses: httpx.Response):
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self), base_url="http://api")


def _rate_limited(retry_after: str | None) -> httpx.Response:
    # The body the API's own limiter sends: it has no "status" key.
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return httpx.Response(429, headers=headers, json={"error": "RateLimitExceeded"})


@pytest.fixture
def loader(monkeypatch) -> ModuleType:
    """``load_samples`` on a fake clock that only its own sleeps move."""
    module = _load("load_samples")
    now = [1_000.0]
    module.slept = []

    def sleep(seconds: float) -> None:
        module.slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(module.time, "sleep", sleep)
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    return module


class TestWaitingForADocument:
    def test_a_rate_limited_poll_waits_as_told_and_carries_on(self, loader):
        server = _Server(
            _rate_limited("7"), httpx.Response(200, json={"status": "completed"})
        )

        result = loader.wait_for(server.client(), "doc", {}, timeout=60)

        assert result == ("completed", "")
        assert loader.slept == [8], "the seconds asked for, plus one"

    def test_being_rate_limited_does_not_outlast_the_timeout(self, loader):
        server = _Server(_rate_limited("3600"))

        state, _ = loader.wait_for(server.client(), "doc", {}, timeout=10)

        assert state == "timeout"
        assert sum(loader.slept) == 10

    def test_a_failed_document_reports_its_reason(self, loader):
        server = _Server(
            httpx.Response(200, json={"status": "processing"}),
            httpx.Response(200, json={"status": "failed", "error": "No text found."}),
        )

        result = loader.wait_for(server.client(), "doc", {}, timeout=60)

        assert result == ("failed", "No text found.")

    @pytest.mark.parametrize("code", [401, 404, 500])
    def test_any_other_answer_stops_the_wait(self, loader, code):
        server = _Server(httpx.Response(code, json={"detail": "no"}))

        state, reason = loader.wait_for(server.client(), "doc", {}, timeout=60)

        assert state == "failed"
        assert str(code) in reason
        assert len(server.requests) == 1

    def test_polling_stays_inside_the_default_request_budget(self, loader):
        """A slow document must not use up RATE_LIMIT_PER_MINUTE by itself."""
        server = _Server(httpx.Response(200, json={"status": "processing"}))

        loader.wait_for(server.client(), "doc", {}, timeout=60)

        assert len(server.requests) < 60


class TestUploading:
    @pytest.mark.parametrize("retry_after", [None, "soon", "-5", ""])
    def test_an_unusable_retry_after_falls_back_to_a_default(self, loader, retry_after):
        server = _Server(
            _rate_limited(retry_after), httpx.Response(202, json={"document_id": "d1"})
        )

        document_id = loader.upload(server.client(), Path(__file__), {})

        assert document_id == "d1"
        assert loader.slept == [loader.DEFAULT_RETRY_SECONDS]

    def test_retry_after_may_be_a_date(self, loader):
        later = datetime.now(timezone.utc) + timedelta(seconds=40)
        server = _Server(
            _rate_limited(format_datetime(later, usegmt=True)),
            httpx.Response(202, json={"document_id": "d1"}),
        )

        assert loader.upload(server.client(), Path(__file__), {}) == "d1"
        assert 35 <= loader.slept[0] <= 42


class TestTheLoaderAsACommand:
    def _run(self, loader, monkeypatch, capsys, routes, *arguments) -> tuple[int, str]:
        def answer(request: httpx.Request) -> httpx.Response:
            return routes[request.url.path]

        transport = httpx.MockTransport(answer)
        real_client = httpx.Client
        monkeypatch.setattr(
            loader.httpx,
            "Client",
            lambda **options: real_client(transport=transport, **options),
        )
        monkeypatch.setattr(
            sys, "argv", ["load_samples.py", "--pattern", "INV-2025-1001.pdf", *arguments]
        )
        return loader.main(), capsys.readouterr().out

    @pytest.fixture
    def routes(self) -> dict[str, httpx.Response]:
        return {
            "/api/health": httpx.Response(200, json={"status": "healthy"}),
            "/api/auth/token": httpx.Response(200, json={"access_token": "t"}),
            "/api/documents/upload": httpx.Response(202, json={"document_id": "d1"}),
            "/api/documents/d1/status": httpx.Response(200, json={"status": "completed"}),
            "/api/rag/stats": httpx.Response(
                200,
                json={"vector_store": {"document_count": 3}, "embeddings_are_real": True},
            ),
        }

    def test_a_clean_load_succeeds(self, loader, monkeypatch, capsys, routes):
        code, output = self._run(loader, monkeypatch, capsys, routes)

        assert code == loader.EXIT_OK
        assert "3 searchable chunks" in output

    @pytest.mark.parametrize("arguments", [(), ("--no-wait",)])
    def test_a_rejected_upload_is_not_reported_as_success(
        self, loader, monkeypatch, capsys, routes, arguments
    ):
        routes["/api/documents/upload"] = httpx.Response(415, json={"detail": "no"})

        code, _ = self._run(loader, monkeypatch, capsys, routes, *arguments)

        assert code == loader.EXIT_SOME_FAILED

    def test_unreadable_statistics_are_not_reported_as_an_empty_index(
        self, loader, monkeypatch, capsys, routes
    ):
        routes["/api/rag/stats"] = _rate_limited("5")

        code, output = self._run(loader, monkeypatch, capsys, routes)

        assert code == loader.EXIT_OK
        assert "0 searchable chunks" not in output
        assert "keyword-only" not in output


class TestRetrievalEvaluation:
    @pytest.fixture
    def evaluator(self, tmp_path, monkeypatch) -> ModuleType:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        # evaluate() writes these; registering them here restores them after.
        for name in ("HYBRID_RETRIEVAL", "RERANK_RESULTS"):
            monkeypatch.setenv(name, os.environ.get(name, ""))
        module = _load("eval_retrieval")
        yield module
        monkeypatch.undo()
        reload_settings()

    async def test_no_workspace_is_left_behind(self, evaluator, tmp_path):
        scores = await evaluator.evaluate(hybrid=True, rerank=False)

        assert scores["documents_indexed"] == 22
        assert list(tmp_path.glob("roneira-eval-*")) == []

    async def test_no_workspace_is_left_behind_by_a_failed_run(
        self, evaluator, tmp_path, monkeypatch
    ):
        from backend.services.retrieval_service import RetrievalService

        async def broken(self, *args, **kwargs):
            raise RuntimeError("index unavailable")

        monkeypatch.setattr(RetrievalService, "prepare_index", broken)

        with pytest.raises(RuntimeError, match="index unavailable"):
            await evaluator.evaluate(hybrid=True, rerank=False)

        assert list(tmp_path.glob("roneira-eval-*")) == []

    @pytest.mark.parametrize(
        ("first", "embeddings", "reranker", "status"),
        [
            (9, True, True, 0),
            (8, True, True, 1),
            (13, False, True, 1),
            (13, True, False, 1),
        ],
    )
    async def test_the_minimum_needs_both_models(
        self, evaluator, monkeypatch, first, embeddings, reranker, status
    ):
        """Without the re-ranker the score is close enough to hide that it is gone."""

        async def evaluate(hybrid, rerank):
            combined = hybrid and rerank
            return {
                "embeddings_are_real": embeddings,
                "reranked": rerank and reranker,
                "first": first if combined else 0,
                "recall@1": 0.0,
                "recall@3": 0.0,
                "recall@5": 0.0,
                "mrr": 0.0,
                "misses": [],
            }

        monkeypatch.setattr(evaluator, "evaluate", evaluate)
        for options in (["--compare"], []):
            arguments = ["eval_retrieval.py", *options, "--minimum", "9"]
            monkeypatch.setattr("sys.argv", arguments)
            assert await evaluator.main() == status


class TestTheDocumentedPurgeCommand:
    """Run the command out of docs/DEPLOYMENT.md, as an operator would."""

    @pytest.fixture
    def program(self) -> str:
        guide = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")
        section = guide.split("### Retention", 1)[1]
        program = section.split('python -c "\n', 1)[1].split('\n"\n```', 1)[0]
        assert not set('"$`\\') & set(program), "the shell would change these"
        return program

    def test_it_deletes_expired_files(self, program, tmp_path):
        database = tmp_path / "purge.db"

        async def create_schema() -> None:
            manager = DatabaseManager(database_url=f"sqlite+aiosqlite:///{database}")
            await manager.initialize()
            await manager.close()

        asyncio.run(create_schema())

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        files = {}
        connection = sqlite3.connect(database)
        columns = [row[1:4] for row in connection.execute("PRAGMA table_info(documents)")]
        for name, age in (("old", 45), ("new", 1), ("missing", 45)):
            files[name] = tmp_path / f"{name}.pdf"
            if name != "missing":
                files[name].write_bytes(b"%PDF-1.4")
            known = {
                "id": name,
                "storage_path": str(files[name]),
                "created_at": str(now - timedelta(days=age)),
                "updated_at": str(now - timedelta(days=age)),
                "status": "COMPLETED",
            }
            row = {
                column: known.get(column, 0 if "INT" in kind.upper() else "x")
                for column, kind, required in columns
                if required or column in known
            }
            marks = ", ".join("?" for _ in row)
            connection.execute(
                f"INSERT INTO documents ({', '.join(row)}) VALUES ({marks})",  # noqa: S608
                list(row.values()),
            )
        connection.commit()
        connection.close()

        result = subprocess.run(
            [sys.executable, "-c", program],
            cwd=ROOT,
            env={
                **os.environ,
                "DATABASE_URL": f"sqlite+aiosqlite:///{database}",
                "SOURCE_RETENTION_DAYS": "30",
            },
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
        assert "removed 1 expired source files" in result.stdout
        assert not files["old"].exists()
        assert files["new"].exists()
        # Run in the wrong folder, it finds none of the files. They must stay on
        # record, or deleting the document later would leave them behind.
        assert "missing.pdf" in result.stderr
        connection = sqlite3.connect(database)
        kept = connection.execute(
            "SELECT id FROM documents WHERE storage_path IS NOT NULL ORDER BY id"
        ).fetchall()
        connection.close()
        assert kept == [("missing",), ("new",)]
