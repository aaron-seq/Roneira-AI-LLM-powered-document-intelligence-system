"""The Compose files pass on settings that exist, and publish what they should."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Set

import pytest
import yaml
from pydantic import AliasChoices

from backend.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT = "docker-compose.yml"
PRODUCTION = "docker-compose.production.yml"


def _services(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]


def _variables_read_by_the_service() -> Set[str]:
    names = set()
    for name, field in Settings.model_fields.items():
        alias = field.validation_alias
        choices = alias.choices if isinstance(alias, AliasChoices) else [alias or name]
        names |= {str(choice).upper() for choice in choices}
    gunicorn = (ROOT / "gunicorn.conf.py").read_text(encoding="utf-8")
    names |= set(re.findall(r"""os\.getenv\(["'](\w+)["']""", gunicorn))
    # Gunicorn reads this one without being told to.
    return names | {"FORWARDED_ALLOW_IPS"}


@pytest.mark.parametrize("compose", [DEVELOPMENT, PRODUCTION])
def test_compose_sets_only_variables_the_service_reads(compose):
    """An operator who sets anything else would see no effect and no error."""
    assert set(_services(compose)["api"]["environment"]) <= (
        _variables_read_by_the_service()
    )


@pytest.mark.parametrize(
    "name",
    [
        "SECRET_KEY",
        "ALLOWED_HOSTS",
        "ALLOWED_ORIGINS",
        "DEMO_USER_PASSWORD",
        "ADMIN_USER_PASSWORD",
    ],
)
def test_production_compose_requires_what_production_startup_requires(name):
    value = _services(PRODUCTION)["api"]["environment"].get(name) or ""
    assert value.startswith(f"${{{name}:?")


@pytest.mark.parametrize(
    "name",
    [
        "DB_AUTO_MIGRATE",
        "FORWARDED_ALLOW_IPS",
        "GRACEFUL_TIMEOUT",
        "KEEPALIVE",
        "LOG_LEVEL",
        "MAX_FILE_SIZE",
        "OLLAMA_TIMEOUT",
        "RATE_LIMIT_EXPENSIVE_PER_MINUTE",
        "RATE_LIMIT_PER_MINUTE",
        "REQUIRE_REAL_EMBEDDINGS",
        "RETAIN_SOURCE_FILES",
        "SOURCE_RETENTION_DAYS",
        "WORKER_TIMEOUT",
        "WORKERS",
    ],
)
def test_production_compose_passes_a_setting_on_without_a_second_default(name):
    environment = _services(PRODUCTION)["api"]["environment"]
    assert name in environment
    assert environment[name] is None


def test_development_ports_are_published_on_one_configurable_address():
    published = [
        port
        for service in _services(DEVELOPMENT).values()
        for port in service.get("ports", [])
    ]
    assert len(published) == 4
    for port in published:
        assert port.startswith("${BIND_ADDRESS:-127.0.0.1}:"), port


@pytest.mark.parametrize("compose", [DEVELOPMENT, PRODUCTION])
def test_images_are_pinned(compose):
    for service in _services(compose).values():
        if "image" in service:
            assert not service["image"].endswith(":latest"), service["image"]
            assert ":" in service["image"], service["image"]
