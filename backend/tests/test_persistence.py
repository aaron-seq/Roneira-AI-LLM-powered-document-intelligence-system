"""Durability of document state across application restarts.

Document status used to live in ``DocumentProcessorService.processing_status``,
a plain dict on a singleton. Restarting the process — or simply running a
second worker — lost every upload, and ``GET /api/documents`` returned only
whatever that worker happened to hold.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from backend.repositories.document_repository import ANY_OWNER


def _wait(client, headers, document_id, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/documents/{document_id}/status", headers=headers).json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    pytest.fail("document did not finish processing")


@pytest.fixture
def restartable_env(tmp_path, monkeypatch):
    """Point the app at a fresh database under tmp_path.

    These tests deliberately rebuild the settings singleton, so the cache is
    restored afterwards. Without that, every later test in the session would
    keep resolving this fixture's temporary paths and throwaway secret key.
    """
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("SECRET_KEY", "restart-test-secret-key-abcdefghijklmnop")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'restart.db'}")
    monkeypatch.setenv("UPLOAD_DIRECTORY", str(tmp_path / "uploads"))
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "old-index"))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "10000")
    monkeypatch.setenv("RATE_LIMIT_EXPENSIVE_PER_MINUTE", "10000")

    yield tmp_path

    # monkeypatch has now reverted the environment; rebuild the cached
    # settings from it so the session-scoped app keeps working.
    from backend.core.config import reload_settings

    reload_settings()


def _boot():
    """Build and start a fresh application instance."""
    from backend.core.config import reload_settings
    from backend.main import create_application

    reload_settings()
    return create_application()


class TestTheWorkingFolder:
    def test_nothing_is_written_into_it(self, restartable_env, monkeypatch):
        """In the development container it is the clone, which belongs to someone else."""
        folder = restartable_env / "clone"
        folder.mkdir()
        monkeypatch.chdir(folder)

        with TestClient(_boot()) as client:
            assert client.get("/api/health/live").status_code == 200

        assert list(folder.iterdir()) == []


class TestConcurrentStartup:
    """Every gunicorn worker runs the schema bootstrap at once.

    ``create_all(checkfirst=True)`` probes for the table and *then* issues
    CREATE TABLE, so two workers can both find it missing and both create it.
    The loser got "table documents already exists" and the process died during
    startup — timing-dependent, so the same image passed CI on one run and
    exited on the next.
    """

    @pytest.mark.asyncio
    async def test_many_managers_can_initialise_the_same_database(self, tmp_path):
        import asyncio

        from backend.core.database import DatabaseManager

        url = f"sqlite+aiosqlite:///{tmp_path / 'race.db'}"
        managers = [DatabaseManager(database_url=url) for _ in range(8)]

        # Concurrently, as gunicorn does — not one after another.
        await asyncio.gather(*(m.initialize() for m in managers))

        try:
            assert all(m.is_initialized for m in managers)
            assert await managers[0]._missing_tables() == []
        finally:
            await asyncio.gather(*(m.close() for m in managers))

    @pytest.mark.asyncio
    async def test_a_real_failure_still_raises(self, tmp_path):
        """The recheck must not turn every database error into a shrug."""
        from sqlalchemy.exc import OperationalError

        from backend.core.database import DatabaseManager

        # A directory that does not exist: SQLite cannot open the file, and no
        # amount of retrying will change that.
        manager = DatabaseManager(
            database_url=f"sqlite+aiosqlite:///{tmp_path / 'nope' / 'x.db'}"
        )
        with pytest.raises(OperationalError):
            await manager.initialize()


class TestDocumentsSurviveRestart:
    def test_a_document_is_still_listed_after_a_restart(self, restartable_env):
        payload = b"Board minutes: the Zephyr acquisition was approved."

        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            upload = client.post(
                "/api/documents/upload",
                headers=headers,
                files={"file": ("minutes.txt", payload, "text/plain")},
            )
            document_id = upload.json()["document_id"]
            _wait(client, headers, document_id)

        # Second boot: new process-equivalent, same storage.
        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            status = client.get(f"/api/documents/{document_id}/status", headers=headers)
            assert status.status_code == 200, "document was lost across restart"
            assert status.json()["status"] == "completed"

            listing = client.get("/api/documents", headers=headers).json()
            assert document_id in {d["document_id"] for d in listing["documents"]}

    def test_extracted_text_survives_a_restart(self, restartable_env):
        payload = b"Contract clause 7.2 governs termination for convenience."

        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            document_id = client.post(
                "/api/documents/upload",
                headers=headers,
                files={"file": ("contract.txt", payload, "text/plain")},
            ).json()["document_id"]
            _wait(client, headers, document_id)

        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            detail = client.get(f"/api/documents/{document_id}", headers=headers)
            assert "clause 7.2" in detail.json()["result"]["original_text"]

    def test_ownership_is_still_enforced_after_a_restart(self, restartable_env):
        payload = b"Private note about the Contoso renewal."

        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            document_id = client.post(
                "/api/documents/upload",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": ("note.txt", payload, "text/plain")},
            ).json()["document_id"]

        with TestClient(_boot()) as client:
            admin = client.post(
                "/api/auth/token", data={"username": "admin", "password": "admin123"}
            ).json()["access_token"]
            probe = client.get(
                f"/api/documents/{document_id}/status",
                headers={"Authorization": f"Bearer {admin}"},
            )
            assert probe.status_code == 404


class TestInterruptedProcessing:
    @pytest.mark.asyncio
    async def test_a_restart_fails_what_the_last_run_left_unfinished(
        self, restartable_env, monkeypatch
    ):
        from backend.core.config import get_settings
        from backend.core.database import DatabaseManager
        from backend.core.models import DocumentStatus
        from backend.repositories.document_repository import DocumentRepository

        app = _boot()
        manager = DatabaseManager()
        await manager.initialize()
        repository = DocumentRepository(manager)
        monkeypatch.setattr(get_settings(), "retain_source_files", False)
        for status in DocumentStatus:
            source = restartable_env / f"{status.value}.txt"
            source.write_text("x")
            await repository.create(
                storage_path=str(source),
                document_id=status.value,
                owner_id="user-1",
                filename=f"{status.value}.txt",
                size_bytes=1,
                checksum=status.value,
            )
            await repository.update_progress(status.value, status=status)

        with TestClient(app):
            pass

        after = {
            status.value: await repository.get(status.value, owner_id=ANY_OWNER)
            for status in DocumentStatus
        }
        await manager.close()
        assert after["completed"].status == DocumentStatus.COMPLETED
        assert after["failed"].error is None, "an earlier failure keeps its own record"
        for name in ("queued", "processing"):
            assert after[name].status == DocumentStatus.FAILED
            assert "upload it again" in after[name].error
            assert not (restartable_env / f"{name}.txt").exists()
            assert after[name].storage_path is None
        assert (restartable_env / "completed.txt").exists()


class TestSourceFileRetention:
    def test_the_source_file_is_kept_on_disk_by_default(self, restartable_env):
        """Deleting sources made every citation impossible to verify."""
        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            document_id = client.post(
                "/api/documents/upload",
                headers=headers,
                files={"file": ("kept.txt", b"Retained content.", "text/plain")},
            ).json()["document_id"]
            _wait(client, headers, document_id)

        stored = list((restartable_env / "uploads").rglob("*"))
        assert any(path.is_file() for path in stored), "source file was deleted"

    def test_retention_can_be_disabled(self, restartable_env, monkeypatch):
        """Deployments that must not retain documents at rest need this."""
        monkeypatch.setenv("RETAIN_SOURCE_FILES", "false")

        with TestClient(_boot()) as client:
            token = client.post(
                "/api/auth/token", data={"username": "demo", "password": "demo"}
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            document_id = client.post(
                "/api/documents/upload",
                headers=headers,
                files={"file": ("transient.txt", b"Ephemeral content.", "text/plain")},
            ).json()["document_id"]
            _wait(client, headers, document_id)

            # The document record remains; only the file is gone.
            assert (
                client.get(
                    f"/api/documents/{document_id}/status", headers=headers
                ).status_code
                == 200
            )
            assert (
                client.get(
                    f"/api/documents/{document_id}/source", headers=headers
                ).status_code
                == 410
            )

        files = [p for p in (restartable_env / "uploads").rglob("*") if p.is_file()]
        assert not files, f"source files remained despite retention being off: {files}"
