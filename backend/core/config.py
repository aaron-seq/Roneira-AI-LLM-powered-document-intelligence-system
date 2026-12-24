"""Application configuration.

Settings are read from environment variables (and a local ``.env`` file).
Every field below is a knob a real deployment needs; anything documented in
``.env.example`` is defined here, so documented variables actually take effect.

Note on naming: pydantic-settings v2 resolves environment variables from the
*field name* (case-insensitively). Where the public environment variable name
differs from the field name we set an explicit ``validation_alias`` rather than
the ``env=`` keyword, which pydantic v2 silently ignores.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from typing import Annotated, Any, List, Literal
from urllib.parse import parse_qsl, urlencode

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import make_url

logger = logging.getLogger(__name__)

#: Longer than either built-in default, so both are refused.
MIN_PRODUCTION_PASSWORD_LENGTH = 12

#: What a PostgreSQL URL can set after the ``?``: the arguments of SQLAlchemy's
#: asyncpg driver that work as text, and the two libpq names translated for it.
DATABASE_URL_OPTIONS = {
    "channel_binding",
    "database",
    "gsslib",
    "host",
    "krbsrvname",
    "passfile",
    "password",
    "port",
    "prepared_statement_cache_size",
    "service",
    "servicefile",
    "ssl",
    "sslmode",
    "target_session_attrs",
    "user",
}

#: Common ones that asyncpg does not have. An error names no others, because what
#: looks like an option can be the end of a password.
REFUSED_DATABASE_URL_OPTIONS = {
    "application_name",
    "connect_timeout",
    "connection_limit",
    "gssencmode",
    "keepalives",
    "options",
    "pgbouncer",
    "pool_timeout",
    "schema",
    "sslcert",
    "sslkey",
    "sslrootcert",
}

_ESCAPING_HELP = "In a password, write @ as %40, : as %3A, / as %2F and ? as %3F."

#: User name and password, read as SQLAlchemy does: a password may contain "/" or "?".
_CREDENTIALS = re.compile(r"(?:[^:/]*(?::(?:[^@/]*|[^@?]*))?@)?")

# Anyone can read these in this repository. Refused outside development.
INSECURE_SECRET_KEYS = {
    "local-development-secret-key-change-me-0123456789",
    "your-secret-key-change-in-production",
    "your-super-secret-key-change-this-in-production",
    "a-dev-secret-key",
    "changeme",
    "secret",
}


class Settings(BaseSettings):
    """Application configuration."""

    # ---------------------------------------------------------------- app
    # No validation_alias here: with case_sensitive=False the environment
    # variables APP_NAME and ENVIRONMENT already resolve to these field names.
    # Declaring AliasChoices("ENVIRONMENT", "environment") was actively harmful
    # — pydantic resolves AliasChoices by *alias order*, not by source priority,
    # so an ambient ENVIRONMENT variable silently overrode an explicit
    # Settings(environment=...) argument. That is what made every production
    # hardening test construct a development config and assert nothing.
    app_name: str = Field(default="Roneira Document Intelligence")
    # Where the public variable name genuinely differs from the field name an
    # alias is required. The field name is listed first so an explicit keyword
    # argument still wins over the environment.
    version: str = Field(
        default="2.1.0",
        validation_alias=AliasChoices("version", "APP_VERSION", "VERSION"),
    )
    environment: Literal["development", "test", "staging", "production"] = Field(
        default="development",
    )
    debug: bool = Field(default=True)

    # ----------------------------------------------------------- security
    secret_key: str = Field(default="your-secret-key-change-in-production")
    algorithm: str = Field(
        default="HS256",
        validation_alias=AliasChoices("algorithm", "JWT_ALGORITHM", "ALGORITHM"),
    )
    access_token_expire_minutes: int = Field(default=30, ge=1)

    #: When false, every document/chat endpoint is reachable without a token.
    #: Useful for a local kick-the-tyres run; refused in production.
    require_authentication: bool = Field(default=True)

    #: Passwords for the two built-in accounts. The defaults are public, so
    #: production refuses them.
    demo_user_password: str = Field(default="demo", repr=False)
    admin_user_password: str = Field(default="admin123", repr=False)

    #: Requests per minute for each signed-in user, or for each address without a
    #: valid token. Applied to the whole API.
    rate_limit_per_minute: int = Field(default=60, ge=1)
    #: Tighter budget for the expensive endpoints (upload, chat, search).
    rate_limit_expensive_per_minute: int = Field(default=20, ge=1)

    # ----------------------------------------------------------- database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./document_intelligence.db",
    )

    #: Run pending Alembic migrations during startup.
    #:
    #: Convenient, and the default, because a single-container deployment has
    #: nowhere else to run them. Turn it off where migrations are a deliberate,
    #: observable step — a Kubernetes init container, a release job, or a
    #: ``alembic upgrade head`` in the deploy pipeline — so a schema change is
    #: never applied by whichever replica happens to boot first.
    db_auto_migrate: bool = Field(default=True)

    #: Log every SQL statement. Separate from ``debug``, which is on by default:
    #: one development start runs over a hundred of them.
    db_echo: bool = Field(default=False)

    # ---------------------------------------------------------------- llm
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2:3b")
    ollama_timeout: int = Field(default=120, ge=1)
    #: Tokens for a prompt and its answer together. Ollama keeps memory for all
    #: of them, whether they are used or not.
    ollama_num_ctx: int = Field(default=8192, ge=2048)

    # ---------------------------------------------------- document intake
    upload_directory: str = Field(default="./uploads")
    max_file_size: int = Field(default=50 * 1024 * 1024, ge=1024)

    #: Keep the uploaded source file after processing. Required for the
    #: "open the original at the cited page" workflow; disable it when a
    #: deployment must not retain customer documents at rest.
    retain_source_files: bool = Field(default=True)
    #: Delete retained source files older than this. 0 disables expiry.
    source_retention_days: int = Field(default=30, ge=0)

    enable_ocr: bool = Field(default=True)
    tesseract_path: str = Field(default="")

    # ---------------------------------------------------------------- rag
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    #: Where older versions kept their search index. Used only to remove it.
    vector_store_path: str = Field(default="./chroma_db")
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=200, ge=0)
    max_conversation_history: int = Field(default=10, ge=1)
    #: Minimum similarity a chunk must reach before it is shown as a citation.
    retrieval_min_score: float = Field(default=0.15, ge=0.0, le=1.0)

    #: Re-rank the vector candidates by combining semantic rank with keyword
    #: overlap. Vector search alone is weak on exact tokens — invoice numbers,
    #: surnames, product codes — where a topically similar chunk can outrank
    #: the one containing the literal term the question asked for.
    hybrid_retrieval: bool = Field(default=True)

    #: Re-score the retrieved candidates with a cross-encoder, which reads the
    #: question and the passage together instead of comparing two vectors that
    #: were computed independently. Materially more accurate at ranking the
    #: right passage first; costs a ~80MB model download and roughly 100ms per
    #: query on CPU. Off leaves retrieval on embedding similarity.
    rerank_results: bool = Field(default=True)
    rerank_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    #: Refuse to start unless a real embedding model loads. Otherwise the
    #: service falls back to keyword-only lexical matching, which works but
    #: cannot match paraphrases — set this true where that is unacceptable.
    require_real_embeddings: bool = Field(default=False)

    # --------------------------------------------------------------- cors
    allowed_origins: Annotated[List[str], NoDecode] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
        ]
    )
    #: Host header allow-list. Permissive by default so local and containerised
    #: runs work without configuration; the production validator below refuses
    #: to start with "*" or an empty list, which forces a real list exactly
    #: where it matters.
    allowed_hosts: Annotated[List[str], NoDecode] = Field(default=["*"])

    # ------------------------------------------------------ observability
    metrics_enabled: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    # ------------------------------------------------------------- server
    #: Number of Gunicorn worker processes. Multiple workers are refused until
    #: conversations, upload progress and rate limits move out of process.
    workers: int = Field(default=1, ge=1)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # Startup errors are logged, and the input holds the secrets.
        hide_input_in_errors=True,
    )

    # ---------------------------------------------------------- validators
    @field_validator("allowed_origins", "allowed_hosts", mode="before")
    @classmethod
    def _parse_csv_list(cls, value):
        """Accept a JSON array or a comma-separated string.

        Both forms appear in the wild — docker-compose files tend to use CSV,
        Kubernetes manifests JSON — and accepting only one silently produces a
        single-element list containing the whole string.
        """
        if not isinstance(value, str):
            return value

        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON list: {value!r}") from exc
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a JSON array, got {type(parsed).__name__}")
            return [str(item).strip() for item in parsed if str(item).strip()]

        return [item.strip() for item in stripped.split(",") if item.strip()]

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalise_database_url(cls, value: Any) -> Any:
        """Rewrite standard PostgreSQL URLs to the asyncpg dialect.

        Managed providers emit ``postgres://`` or ``postgresql://`` with libpq
        query parameters. SQLAlchemy's async engine needs
        ``postgresql+asyncpg://``. asyncpg calls ``sslmode`` ``ssl``, and has no
        ``channel_binding`` option.
        """
        if not isinstance(value, str):
            return value

        stripped = value.strip()
        scheme, separator, rest = stripped.partition("://")
        if not separator or scheme.lower() not in {
            "postgres",
            "postgresql",
            "postgresql+asyncpg",
        }:
            return value

        credentials = _CREDENTIALS.match(rest).group()
        location, _, query = rest[len(credentials) :].partition("?")
        params = parse_qsl(query, keep_blank_values=True)
        keys = {key for key, _ in params}
        if ("channel_binding", "require") in params:
            logger.warning(
                "DATABASE_URL asks for channel_binding=require. The asyncpg driver "
                "cannot do that and connects without it (docs/DEPLOYMENT.md)."
            )
        # The driver would fail on others at the first connection.
        if unknown := keys - DATABASE_URL_OPTIONS:
            named = ", ".join(sorted(unknown & REFUSED_DATABASE_URL_OPTIONS))
            raise ValueError(
                "DATABASE_URL has options that the asyncpg driver cannot use"
                f"{named and f': {named}'}. It knows only "
                f"{', '.join(sorted(DATABASE_URL_OPTIONS))}. {_ESCAPING_HELP}"
            )
        options = [
            ("ssl" if key == "sslmode" else key, param)
            for key, param in params
            if key != "channel_binding" and not (key == "sslmode" and "ssl" in keys)
        ]
        url = f"postgresql+asyncpg://{credentials}{location}"
        if options:
            url += f"?{urlencode(options, safe='/')}"
        try:
            make_url(url)
        except ValueError:
            # Its own text can show a part of the address.
            raise ValueError(f"DATABASE_URL cannot be read. {_ESCAPING_HELP}") from None
        return url

    @field_validator("workers")
    @classmethod
    def _enforce_single_worker(cls, value: int) -> int:
        if value > 1:
            raise ValueError(
                f"WORKERS={value} is not supported: conversations, upload "
                "progress and rate limits are kept in the memory of one process "
                "(WORKERS=1)."
            )
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Unsupported log level: {value}")
        return level

    @model_validator(mode="after")
    def _check_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size}); otherwise chunking never advances."
            )
        return self

    @model_validator(mode="after")
    def _enforce_production_hardening(self) -> "Settings":
        """Fail fast on configurations that are unsafe outside development.

        A demo secret key or an unauthenticated API is fine on a laptop and
        catastrophic on the internet. Catching it at startup is far cheaper
        than discovering it from an incident.
        """
        if self.environment != "production":
            return self

        problems: List[str] = []
        if self.secret_key in INSECURE_SECRET_KEYS:
            problems.append(
                "SECRET_KEY is still the example placeholder. Generate one with "
                '`python -c "import secrets; print(secrets.token_urlsafe(48))"`.'
            )
        if len(self.secret_key) < 32:
            problems.append("SECRET_KEY must be at least 32 characters.")
        if not self.require_authentication:
            problems.append(
                "REQUIRE_AUTHENTICATION=false exposes every document endpoint "
                "anonymously and is not permitted in production."
            )
        if "*" in self.allowed_origins:
            problems.append("ALLOWED_ORIGINS must not be '*' with credentialed CORS.")
        if "allowed_origins" not in self.model_fields_set:
            problems.append("ALLOWED_ORIGINS must be set to the web app's address.")
        # An empty list skips TrustedHostMiddleware exactly as "*" does.
        if not self.allowed_hosts or "*" in self.allowed_hosts:
            problems.append("ALLOWED_HOSTS must not be empty or '*' in production.")
        if self.debug:
            problems.append("DEBUG must be false in production.")
        for name in ("demo_user_password", "admin_user_password"):
            if len(getattr(self, name)) < MIN_PRODUCTION_PASSWORD_LENGTH:
                problems.append(
                    f"{name.upper()} must be set, with at least "
                    f"{MIN_PRODUCTION_PASSWORD_LENGTH} characters. The built-in "
                    "accounts can sign in, and their default passwords are public."
                )

        if problems:
            raise ValueError(
                "Refusing to start with an unsafe production configuration:\n  - "
                + "\n  - ".join(problems)
            )
        return self

    # ---------------------------------------------------------- properties
    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def docs_enabled(self) -> bool:
        """Interactive API docs are on everywhere except production."""
        return not self.is_production


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the settings cache and re-read the environment.

    Only used by tests and by ``scripts/`` helpers that mutate the environment.
    """
    get_settings.cache_clear()
    return get_settings()
