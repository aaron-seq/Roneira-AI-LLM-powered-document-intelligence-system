"""The deployment files do what the deployment guide says."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Set
from urllib.parse import urlsplit

import pytest
import yaml
from pydantic import AliasChoices

from backend.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT = "docker-compose.yml"
PRODUCTION = "docker-compose.production.yml"
REQUIRED_IN_PRODUCTION = [
    "SECRET_KEY",
    "ALLOWED_HOSTS",
    "ALLOWED_ORIGINS",
    "DEMO_USER_PASSWORD",
    "ADMIN_USER_PASSWORD",
]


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


@pytest.mark.parametrize("name", REQUIRED_IN_PRODUCTION)
def test_production_compose_requires_what_production_startup_requires(name):
    value = _services(PRODUCTION)["api"]["environment"].get(name) or ""
    assert value.startswith(f"${{{name}:?")


def test_render_blueprint_names_every_required_variable_and_no_unknown_one():
    text = (ROOT / "deployment/render.yaml").read_text(encoding="utf-8")
    (service,) = yaml.safe_load(text)["services"]
    names = {variable["key"] for variable in service["envVars"]}
    assert names >= set(REQUIRED_IN_PRODUCTION)
    # The last one is read by Python itself.
    assert names <= _variables_read_by_the_service() | {"PYTHONPATH"}


#: What production Compose decides itself: values that differ inside a container,
#: and authentication, which production does not let anybody turn off.
FIXED_IN_PRODUCTION = {
    "ENVIRONMENT",
    "DEBUG",
    "REQUIRE_AUTHENTICATION",
    "PORT",
    "UPLOAD_DIRECTORY",
    "PROCESSED_FILES_DIRECTORY",
    "VECTOR_STORE_PATH",
    "TESSERACT_PATH",
}
WITH_A_DEFAULT_FOR_CONTAINERS = {
    "DATABASE_URL",
    "OLLAMA_BASE_URL",
    "FORWARDED_ALLOW_IPS",
}


def test_production_compose_passes_every_other_setting_on():
    """Without a default of its own, which would hide a change of the real one."""
    environment = _services(PRODUCTION)["api"]["environment"]
    passed_on = {name for name, value in environment.items() if value is None}
    assert passed_on == (
        _variables_read_by_the_service()
        - {"VERSION", "ALGORITHM"}  # read, but .env.example names the longer ones
        - FIXED_IN_PRODUCTION
        - WITH_A_DEFAULT_FOR_CONTAINERS
        - set(REQUIRED_IN_PRODUCTION)
    )
    for name in WITH_A_DEFAULT_FOR_CONTAINERS:
        assert environment[name].startswith(f"${{{name}:-")


def test_production_compose_bakes_the_models_that_the_service_will_load():
    api = _services(PRODUCTION)["api"]
    models = {"EMBEDDING_MODEL", "RERANK_MODEL"}
    assert models <= {n for n, v in api["build"]["args"].items() if v is None}
    assert models <= api["environment"].keys()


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


def _healthchecks() -> dict:
    checks = {
        compose: " ".join(_services(compose)["api"]["healthcheck"]["test"])
        for compose in (DEVELOPMENT, PRODUCTION)
    }
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    commands = re.findall(r"^HEALTHCHECK (?:\\\n|.)*", dockerfile, re.M)
    assert commands
    return checks | {f"Dockerfile {i}": text for i, text in enumerate(commands)}


@pytest.mark.parametrize("where", _healthchecks())
def test_healthchecks_ask_the_app_over_ipv4(client, where):
    """In the image `localhost` may mean ::1, where the app does not listen."""
    (url,) = re.findall(r"http://\S+", _healthchecks()[where].replace('"', ""))
    address = urlsplit(url)
    assert (address.hostname, address.port) == ("127.0.0.1", 8000)
    assert client.get(address.path).status_code == 200


def test_the_image_prepares_every_folder_that_is_mounted():
    """Docker gives a new volume to root unless the image has the folder."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    (prepared,) = re.findall(
        r"^RUN mkdir -p (.*?)&& chown -R app:app /app ", dockerfile, re.M | re.S
    )
    for compose in (DEVELOPMENT, PRODUCTION):
        for volume in _services(compose)["api"]["volumes"]:
            source, target = volume.split(":")[:2]
            if not source.startswith((".", "/")):
                assert target in prepared.split(), volume


@pytest.mark.parametrize(
    ("setting", "expected"),
    [({}, "127.0.0.1"), ({"HOST": "0.0.0.0"}, "0.0.0.0")],
)
def test_running_the_module_opens_it_to_this_machine_only(setting, expected):
    """The accounts have public passwords until somebody changes them."""
    script = """
import runpy
import uvicorn

uvicorn.run = lambda app, **options: print("host", options["host"])
runpy.run_module("backend.main", run_name="__main__")
"""
    environment = {k: v for k, v in os.environ.items() if k != "HOST"} | setting
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == f"host {expected}"


def test_gunicorn_logs_json_in_production():
    """Through Gunicorn's own logger, which also hands its handlers to Uvicorn."""
    script = """
import runpy
from gunicorn.config import Config
from gunicorn.glogging import Logger

config = Config()
for name, value in runpy.run_path("gunicorn.conf.py").items():
    if name in config.settings:
        config.set(name, value)
Logger(config).error("worker %s stopped", 7)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "ENVIRONMENT": "production"},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    entry = json.loads(result.stdout)
    assert entry["message"] == "worker 7 stopped"
    assert entry["level"] == "ERROR"
