"""What a boot prints, and how SQL logging is turned on."""

from __future__ import annotations

import logging

import pytest

from backend.core.config import reload_settings
from backend.core.database import DatabaseManager
from backend.utils.telemetry import setup_telemetry


@pytest.fixture
def boot(tmp_path, monkeypatch, capsys):
    """Start the database once and return the lines written to stdout."""
    root = logging.getLogger()
    before = root.handlers[:], root.level
    engine_logger = logging.getLogger("sqlalchemy.engine.Engine")
    engine_handlers = engine_logger.handlers[:]
    engine_logger.handlers.clear()

    async def run(**environment: str) -> list[str]:
        monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'boot.db'}")
        monkeypatch.setenv("ENVIRONMENT", "development")
        monkeypatch.setenv("DEBUG", "true")
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        settings = reload_settings()

        setup_telemetry(level="INFO", json_logs=settings.is_production)
        manager = DatabaseManager()
        await manager.initialize()
        await manager.health_check()
        await manager.close()
        return capsys.readouterr().out.splitlines()

    yield run

    monkeypatch.undo()
    reload_settings()
    engine_logger.handlers[:] = engine_handlers
    root.handlers[:], root.level = before


async def test_a_development_boot_does_not_print_sql(boot):
    lines = await boot()

    assert [line for line in lines if "sqlalchemy.engine" in line] == []


async def test_db_echo_prints_each_statement_once(boot):
    lines = await boot(DB_ECHO="true")

    assert len([line for line in lines if line.endswith("SELECT 1")]) == 1
    # One format, the application's own.
    assert all("sqlalchemy.engine.Engine | " in ln for ln in lines if "SELECT 1" in ln)


async def test_db_echo_never_prints_values_in_production(boot):
    """Statement values include the text of the documents."""
    lines = await boot(
        DB_ECHO="true",
        ENVIRONMENT="production",
        DEBUG="false",
        SECRET_KEY="k" * 48,
        ALLOWED_HOSTS="api.example.com",
        ALLOWED_ORIGINS="https://app.example.com",
        DEMO_USER_PASSWORD="a-long-demo-password",
        ADMIN_USER_PASSWORD="a-long-admin-password",
    )

    assert any("INSERT INTO alembic_version" in line for line in lines)
    assert any("parameters hidden" in line for line in lines)
