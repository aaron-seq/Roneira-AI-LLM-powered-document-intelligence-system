"""Configuration behaviour.

Two classes of bug motivated these tests:

* ``Field(env="...")`` is silently ignored by pydantic-settings v2, so
  documented variable names such as ``JWT_ALGORITHM`` had no effect.
* Nothing stopped the service booting in production with the example secret
  key and authentication switched off.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from backend.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]

#: The default in the development Compose file, which anyone can read.
COMPOSE_SECRET_KEY = re.search(
    r"SECRET_KEY: \$\{SECRET_KEY:-(.+)\}",
    (ROOT / "docker-compose.yml").read_text(encoding="utf-8"),
).group(1)


def build(**overrides) -> Settings:
    """Construct settings from explicit values, ignoring any .env file."""
    defaults = {
        "environment": "development",
        "secret_key": "x" * 48,
        "_env_file": None,
    }
    return Settings(**{**defaults, **overrides})


class TestDocumentedVariablesTakeEffect:
    """Every variable named in .env.example must actually be read."""

    @pytest.mark.parametrize(
        "field,value,expected",
        [
            ("embedding_model", "all-mpnet-base-v2", "all-mpnet-base-v2"),
            ("vector_store_path", "/data/chroma_db", "/data/chroma_db"),
            ("chunk_size", 512, 512),
            ("chunk_overlap", 64, 64),
            ("max_conversation_history", 25, 25),
        ],
    )
    def test_rag_settings_are_configurable(self, field, value, expected):
        assert getattr(build(**{field: value}), field) == expected

    def test_jwt_algorithm_env_var_is_honoured(self, monkeypatch):
        """Previously declared as Field(env="JWT_ALGORITHM") and never read."""
        monkeypatch.setenv("JWT_ALGORITHM", "HS512")
        settings = Settings(secret_key="x" * 48, _env_file=None)
        assert settings.algorithm == "HS512"

    def test_app_version_env_var_is_honoured(self, monkeypatch):
        monkeypatch.setenv("APP_VERSION", "9.9.9")
        settings = Settings(secret_key="x" * 48, _env_file=None)
        assert settings.version == "9.9.9"


class TestListParsing:
    def test_comma_separated_origins_become_a_list(self):
        settings = build(allowed_origins="http://a.test, http://b.test")
        assert settings.allowed_origins == ["http://a.test", "http://b.test"]

    def test_json_array_origins_are_accepted(self):
        settings = build(allowed_origins='["http://a.test"]')
        assert settings.allowed_origins == ["http://a.test"]

    def test_blank_entries_are_dropped(self):
        assert build(allowed_hosts="a.test,,b.test").allowed_hosts == [
            "a.test",
            "b.test",
        ]

    def test_csv_env_vars_are_parsed_without_json_decoding_error(self, monkeypatch):
        monkeypatch.setenv("ALLOWED_ORIGINS", "http://a.test, http://b.test")
        monkeypatch.setenv("ALLOWED_HOSTS", "api.example.com,admin.example.com")
        settings = Settings(secret_key="x" * 48, _env_file=None)
        assert settings.allowed_origins == ["http://a.test", "http://b.test"]
        assert settings.allowed_hosts == ["api.example.com", "admin.example.com"]

    def test_json_env_vars_are_still_parsed(self, monkeypatch):
        monkeypatch.setenv("ALLOWED_ORIGINS", '["http://a.test"]')
        settings = Settings(secret_key="x" * 48, _env_file=None)
        assert settings.allowed_origins == ["http://a.test"]

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("a.test, b.test", ["a.test", "b.test"]),
            ("a.test", ["a.test"]),
            ('["a.test", "b.test"]', ["a.test", "b.test"]),
        ],
    )
    @pytest.mark.parametrize("name", ["ALLOWED_ORIGINS", "ALLOWED_HOSTS"])
    def test_lists_are_parsed_from_a_dotenv_file(
        self, tmp_path, monkeypatch, name, raw, expected
    ):
        monkeypatch.delenv(name, raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text(f"{name}={raw}\n", encoding="utf-8")
        settings = Settings(secret_key="x" * 48, _env_file=env_file)
        assert getattr(settings, name.lower()) == expected

    def test_the_shipped_env_example_loads(self, monkeypatch):
        env_example = ROOT / ".env.example"
        # Ambient variables outrank the file and would hide a bad value in it.
        for name in dotenv_values(env_example):
            monkeypatch.delenv(name, raising=False)
        settings = Settings(_env_file=env_example)
        assert settings.environment == "development"
        assert settings.allowed_origins == [
            "http://localhost:3000",
            "http://localhost:5173",
        ]
        assert settings.allowed_hosts == ["*"]

    def test_the_example_lists_exactly_the_variables_that_are_read(self):
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        listed = set(re.findall(r"^#? ?([A-Z][A-Z_]+)=", example, re.MULTILINE))

        # The settings whose variable is not simply the field name.
        renamed = {"version": "APP_VERSION", "algorithm": "JWT_ALGORITHM"}
        read = {renamed.get(name, name.upper()) for name in Settings.model_fields}
        for source, pattern in (
            ("gunicorn.conf.py", r"""os\.getenv\(["'](\w+)["']"""),
            ("backend/main.py", r"""os\.getenv\(["'](\w+)["']"""),
            ("docker-compose.yml", r"\$\{(\w+)"),
            ("docker-compose.production.yml", r"\$\{(\w+)"),
        ):
            read |= set(re.findall(pattern, (ROOT / source).read_text(encoding="utf-8")))

        assert read - listed == set(), "read, but missing from .env.example"
        assert listed - read == set(), "in .env.example, but read by nothing"

    def test_a_copied_example_leaves_the_container_addresses_to_compose(self):
        """`cp .env.example .env && docker compose up` is the documented start.

        A value set here overrides the one in the compose file: localhost, where
        the container has no Ollama, and a database outside the volume.
        """
        values = dotenv_values(ROOT / ".env.example")
        assert "OLLAMA_BASE_URL" not in values
        assert "DATABASE_URL" not in values


class TestValidation:
    def test_overlap_must_be_smaller_than_chunk_size(self):
        """Otherwise the splitter never advances and chunking loops."""
        with pytest.raises(ValidationError, match="chunk_overlap"):
            build(chunk_size=500, chunk_overlap=500)

    def test_unknown_log_level_is_rejected(self):
        with pytest.raises(ValidationError):
            build(log_level="CHATTY")

    def test_log_level_is_normalised_to_upper_case(self):
        assert build(log_level="debug").log_level == "DEBUG"

    def test_unknown_environment_is_rejected(self):
        with pytest.raises(ValidationError):
            build(environment="prd")


def build_production(**overrides) -> Settings:
    """A production configuration that starts, with the given changes."""
    defaults = {
        "environment": "production",
        "debug": False,
        "secret_key": "x" * 48,
        "allowed_hosts": ["api.example.com"],
        "allowed_origins": ["https://app.example.com"],
        "demo_user_password": "a-long-demo-password",
        "admin_user_password": "a-long-admin-password",
        "_env_file": None,
    }
    return Settings(**{**defaults, **overrides})


def test_the_docker_image_bakes_the_default_models():
    """Other weights would not be used, and the container would download again."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    baked = dict(re.findall(r"^ARG (\w+_MODEL)=(.+)$", dockerfile, re.MULTILINE))
    assert baked == {
        "EMBEDDING_MODEL": Settings.model_fields["embedding_model"].default,
        "RERANK_MODEL": Settings.model_fields["rerank_model"].default,
    }


class TestProductionHardening:
    """Unsafe production configurations must fail at startup, not silently."""

    @pytest.mark.parametrize(
        "overrides,problem",
        [
            ({"secret_key": "your-secret-key-change-in-production"}, "placeholder"),
            ({"secret_key": COMPOSE_SECRET_KEY}, "placeholder"),
            ({"secret_key": "tooshort"}, "at least 32 characters"),
            ({"require_authentication": False}, "REQUIRE_AUTHENTICATION"),
            ({"allowed_hosts": ["*"]}, "ALLOWED_HOSTS"),
            # An empty list disables host validation just as "*" does.
            ({"allowed_hosts": ""}, "ALLOWED_HOSTS"),
            ({"allowed_hosts": "[]"}, "ALLOWED_HOSTS"),
            # "*" with allow_credentials=True is the classic CORS mistake.
            ({"allowed_origins": ["*"]}, "ALLOWED_ORIGINS"),
            ({"debug": True}, "DEBUG"),
            # The built-in accounts exist in production too.
            ({"demo_user_password": "demo"}, "DEMO_USER_PASSWORD"),
            ({"demo_user_password": ""}, "DEMO_USER_PASSWORD"),
            ({"admin_user_password": "admin123"}, "ADMIN_USER_PASSWORD"),
            ({"admin_user_password": "short"}, "ADMIN_USER_PASSWORD"),
        ],
    )
    def test_an_unsafe_value_is_refused_by_name(self, overrides, problem):
        with pytest.raises(ValidationError, match=problem) as refused:
            build_production(**overrides)

        # Only the changed value is named, so the operator is sent to the right one.
        assert str(refused.value).count("\n  - ") == 1

    @pytest.mark.parametrize(
        "name", ["ALLOWED_ORIGINS", "DEMO_USER_PASSWORD", "ADMIN_USER_PASSWORD"]
    )
    def test_a_value_left_at_its_development_default_is_refused(self, monkeypatch, name):
        values = {
            "ENVIRONMENT": "production",
            "DEBUG": "false",
            "SECRET_KEY": "x" * 48,
            "ALLOWED_HOSTS": "api.example.com",
            "ALLOWED_ORIGINS": "https://app.example.com",
            "DEMO_USER_PASSWORD": "a-long-demo-password",
            "ADMIN_USER_PASSWORD": "a-long-admin-password",
        }
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        assert Settings(_env_file=None).is_production

        monkeypatch.delenv(name)
        with pytest.raises(ValidationError, match=name):
            Settings(_env_file=None)

    @pytest.mark.parametrize(
        "name", ["secret_key", "demo_user_password", "admin_user_password"]
    )
    def test_a_refused_secret_is_not_printed(self, name):
        """The error ends up in the start-up log."""
        with pytest.raises(ValidationError) as refused:
            Settings(environment="production", _env_file=None, **{name: "hunter2"})

        assert name.upper() in str(refused.value)
        assert "hunter2" not in str(refused.value)

    def test_a_correct_production_config_starts(self):
        settings = build_production()
        assert settings.is_production
        assert settings.docs_enabled is False

    def test_development_keeps_the_built_in_passwords(self):
        assert build().demo_user_password == "demo"

    def test_development_tolerates_the_example_secret(self):
        """Local runs must not require ceremony."""
        settings = build(secret_key="your-secret-key-change-in-production")
        assert settings.environment == "development"
        assert settings.docs_enabled is True


class TestDatabaseUrlNormalisation:
    """Cloud Postgres URLs use postgres:// and sslmode=, which asyncpg rejects."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (
                "postgres://user:pass@db.example.com:5432/roneira",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira",
            ),
            (
                "postgresql://user:pass@db.example.com:5432/roneira",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira",
            ),
            (
                "postgres://user:pass@db.example.com:5432/roneira?sslmode=require",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?ssl=require",
            ),
            (
                "postgresql://user:pass@db.example.com:5432/roneira?sslmode=verify-full&target_session_attrs=any",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?ssl=verify-full&target_session_attrs=any",
            ),
            (
                "postgresql://user:pass@db.example.com/roneira?prepared_statement_cache_size=0",
                "postgresql+asyncpg://user:pass@db.example.com/roneira?prepared_statement_cache_size=0",
            ),
            (
                "postgresql://user:pass@db.example.com/roneira?sslmode=require&channel_binding=require",
                "postgresql+asyncpg://user:pass@db.example.com/roneira?ssl=require",
            ),
            (
                "postgres://user:pa?ss&w=1@db.example.com/roneira?sslmode=require",
                "postgresql+asyncpg://user:pa?ss&w=1@db.example.com/roneira?ssl=require",
            ),
            (
                "postgresql:///roneira?host=/var/run/postgresql",
                "postgresql+asyncpg:///roneira?host=/var/run/postgresql",
            ),
            (
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?sslmode=require",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?ssl=require",
            ),
        ],
    )
    def test_postgres_urls_and_sslmode_are_rewritten_for_asyncpg(self, raw, expected):
        assert build(database_url=raw).database_url == expected

    @pytest.mark.parametrize("asked, warned", [("require", True), ("prefer", False)])
    def test_a_connection_without_channel_binding_is_no_secret(
        self, asked, warned, caplog
    ):
        build(database_url=f"postgresql://user:pa55@db/roneira?channel_binding={asked}")

        assert ("channel_binding=require" in caplog.text) is warned
        assert "pa55" not in caplog.text

    @pytest.mark.parametrize("option", ["application_name", "sslrootcert", "options"])
    def test_options_the_driver_does_not_know_are_named(self, option):
        """The driver fails with a TypeError when it gets one."""
        with pytest.raises(ValidationError, match=option) as caught:
            build(database_url=f"postgresql://user:pa55@db/roneira?{option}=x")

        assert "pa55" not in str(caught.value)

    @pytest.mark.parametrize(
        "rest",
        [
            "user:pa55@w?qz@db.internal/roneira",
            "user:pa55@w?qz&x=1@db.internal/roneira",
            "user:pa55/w?qz@db.internal/roneira",
            "user:pa55?qz%40db.internal/roneira",
            "user:pa55?qz",
            "user:pa55@w:qz@db.internal/roneira",
            "db.internal:5432,qz.internal:5432/roneira",
        ],
    )
    def test_an_address_that_cannot_be_read_is_not_shown(self, rest):
        with pytest.raises(ValidationError, match="%40") as caught:
            build(database_url=f"postgresql://{rest}")

        for part in ("pa55", "qz", "db.internal", "roneira"):
            assert part not in str(caught.value)

    def test_options_with_an_at_sign_do_not_change_the_host(self):
        url = make_url(
            build(
                database_url="postgresql://db:5432/roneira?user=me@srv&sslmode=require"
            ).database_url
        )

        assert (url.host, url.query) == ("db", {"user": "me@srv", "ssl": "require"})

    def test_database_url_env_var_selects_the_asyncpg_dialect(self, monkeypatch):
        monkeypatch.setenv(
            "DATABASE_URL",
            "postgresql://user:pass@db.example.com:5432/roneira?sslmode=require",
        )
        engine = create_async_engine(build().database_url)
        assert engine.dialect.name == "postgresql"
        assert engine.dialect.driver == "asyncpg"
        assert engine.url.query == {"ssl": "require"}

    @pytest.mark.parametrize(
        "sqlite_url",
        [
            "sqlite+aiosqlite:///./document_intelligence.db",
            "sqlite+aiosqlite:////app/data/documents.db",
            "sqlite:///./legacy.db",
        ],
    )
    def test_non_postgres_urls_remain_untouched(self, sqlite_url):
        assert build(database_url=sqlite_url).database_url == sqlite_url


class TestWorkerConfiguration:
    def test_workers_defaults_to_one(self):
        assert build().workers == 1

    def test_multiple_workers_are_refused(self):
        with pytest.raises(ValidationError) as excinfo:
            build(workers=2)
        message = str(excinfo.value)
        assert "in the memory of one process" in message

    def test_zero_workers_are_refused(self):
        with pytest.raises(ValidationError):
            build(workers=0)


class TestDefaultUserPasswords:
    def test_passwords_are_loaded_from_env_file_and_hidden_from_repr(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "DEMO_USER_PASSWORD=from-dotenv-demo\n"
            "ADMIN_USER_PASSWORD=from-dotenv-admin\n",
            encoding="utf-8",
        )
        settings = Settings(secret_key="x" * 48, _env_file=env_file)
        assert settings.demo_user_password == "from-dotenv-demo"
        assert settings.admin_user_password == "from-dotenv-admin"
        assert "from-dotenv-demo" not in repr(settings)
        assert "from-dotenv-admin" not in repr(settings)
