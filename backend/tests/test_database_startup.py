"""Starting against the configured database, alone or beside a running server."""

from __future__ import annotations

import asyncio
import io

import pytest
from alembic import command
from alembic.config import Config

from backend.api.dependencies import initialize_services
from backend.core.config import reload_settings
from backend.core.database import DatabaseManager
from backend.core.models import DocumentStatus


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Settings of its own, put back afterwards."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'app.db'}")
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vectors"))
    reload_settings()
    yield monkeypatch
    monkeypatch.undo()
    reload_settings()


class TestAProvidersAddress:
    """Hosting providers hand out ``postgres://…?sslmode=…``.

    SQLAlchemy knows neither, so using the variable as it stands fails before
    any connection is tried. Nothing listens on port 9: a refused connection
    means that the address was understood.
    """

    @pytest.fixture(autouse=True)
    def provider(self, environment):
        environment.setenv(
            "DATABASE_URL", "postgres://user:pass@127.0.0.1:9/app?sslmode=disable"
        )
        reload_settings()

    def _alembic(self, **options) -> Config:
        # Not from alembic.ini, which would replace the logging of every test.
        config = Config(**options)
        config.set_main_option("script_location", "migrations")
        return config

    def test_the_app_connects_to_it(self):
        with pytest.raises(ConnectionRefusedError):
            asyncio.run(DatabaseManager().initialize())

    def test_migrations_connect_to_it(self):
        with pytest.raises(ConnectionRefusedError):
            command.upgrade(self._alembic(), "head")

    def test_migrations_can_be_printed_for_it(self):
        printed = io.StringIO()
        command.upgrade(self._alembic(output_buffer=printed), "head", sql=True)
        assert "CREATE TABLE documents" in printed.getvalue()


@pytest.mark.asyncio
async def test_a_script_leaves_the_servers_running_work_alone(environment):
    """A maintenance script starts the same services while documents process."""
    server = await initialize_services()
    try:
        await server.document_repository.create(
            document_id="doc",
            owner_id="ann",
            filename="lease.pdf",
            size_bytes=1,
            checksum="c",
        )
        await server.document_repository.update_progress(
            "doc", status=DocumentStatus.PROCESSING, progress=40
        )

        script = await initialize_services()
        await script.db_manager.close()

        document = await server.document_repository.get("doc", owner_id="ann")
        assert document.status == DocumentStatus.PROCESSING
        assert document.progress == 40
    finally:
        await server.db_manager.close()


async def test_the_log_shows_no_options_of_the_address(tmp_path, caplog):
    """Some addresses carry the password there."""
    caplog.set_level("INFO")
    manager = DatabaseManager(f"sqlite+aiosqlite:///{tmp_path}/app.db?timeout=77")
    await manager.initialize()
    await manager.close()

    assert "app.db" in caplog.text
    assert "timeout" not in caplog.text
