"""Configuration behaviour.

Two classes of bug motivated these tests:

* ``Field(env="...")`` is silently ignored by pydantic-settings v2, so
  documented variable names such as ``JWT_ALGORITHM`` had no effect.
* Nothing stopped the service booting in production with the example secret
  key and authentication switched off.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.core.config import Settings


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
            ("vector_store_path", "/data/vectors", "/data/vectors"),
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


class TestProductionHardening:
    """Unsafe production configurations must fail at startup, not silently."""

    def test_placeholder_secret_key_is_refused(self):
        with pytest.raises(ValidationError, match="placeholder"):
            Settings(
                environment="production",
                debug=False,
                secret_key="your-secret-key-change-in-production",
                allowed_hosts=["api.example.com"],
                allowed_origins=["https://app.example.com"],
                _env_file=None,
            )

    def test_short_secret_key_is_refused(self):
        with pytest.raises(ValidationError, match="at least 32 characters"):
            Settings(
                environment="production",
                debug=False,
                secret_key="tooshort",
                allowed_hosts=["api.example.com"],
                allowed_origins=["https://app.example.com"],
                _env_file=None,
            )

    def test_disabling_authentication_is_refused(self):
        with pytest.raises(ValidationError, match="REQUIRE_AUTHENTICATION"):
            Settings(
                environment="production",
                debug=False,
                secret_key="x" * 48,
                require_authentication=False,
                allowed_hosts=["api.example.com"],
                allowed_origins=["https://app.example.com"],
                _env_file=None,
            )

    def test_wildcard_hosts_are_refused(self):
        with pytest.raises(ValidationError, match="ALLOWED_HOSTS"):
            Settings(
                environment="production",
                debug=False,
                secret_key="x" * 48,
                allowed_hosts=["*"],
                allowed_origins=["https://app.example.com"],
                _env_file=None,
            )

    def test_wildcard_origins_are_refused(self):
        """'*' with allow_credentials=True is the classic CORS mistake."""
        with pytest.raises(ValidationError, match="ALLOWED_ORIGINS"):
            Settings(
                environment="production",
                debug=False,
                secret_key="x" * 48,
                allowed_hosts=["api.example.com"],
                allowed_origins=["*"],
                _env_file=None,
            )

    def test_debug_mode_is_refused(self):
        with pytest.raises(ValidationError, match="DEBUG"):
            Settings(
                environment="production",
                debug=True,
                secret_key="x" * 48,
                allowed_hosts=["api.example.com"],
                allowed_origins=["https://app.example.com"],
                _env_file=None,
            )

    def test_a_correct_production_config_starts(self):
        settings = Settings(
            environment="production",
            debug=False,
            secret_key="x" * 48,
            allowed_hosts=["api.example.com"],
            allowed_origins=["https://app.example.com"],
            _env_file=None,
        )
        assert settings.is_production
        assert settings.docs_enabled is False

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
                "postgresql://user:pass@db.example.com:5432/roneira?sslmode=verify-full&application_name=roneira",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?ssl=verify-full&application_name=roneira",
            ),
            (
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?sslmode=require",
                "postgresql+asyncpg://user:pass@db.example.com:5432/roneira?ssl=require",
            ),
        ],
    )
    def test_postgres_urls_and_sslmode_are_rewritten_for_asyncpg(self, raw, expected):
        assert build(database_url=raw).database_url == expected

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
        assert "PersistentClient" in message
        assert "MemoryService" in message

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
