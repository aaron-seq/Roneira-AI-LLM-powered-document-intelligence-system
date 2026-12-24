"""FastAPI application entry point.

Run with::

    uvicorn backend.main:app --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Sequence

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.api.dependencies import (
    cleanup_services,
    initialize_services,
    start_background_model_load,
)
from backend.api.middleware import (
    CorrelationIdMiddleware,
    MetricsMiddleware,
    RateLimitMiddleware,
    RequestBodyLimitMiddleware,
    SecurityHeadersMiddleware,
    UnhandledErrorMiddleware,
)
from backend.api.routers import api_router
from backend.core.config import Settings, get_settings
from backend.services.chroma_cleanup import remove_chroma_folder
from backend.utils.exceptions import (
    AppError,
    app_error_handler,
    unhandled_exception_handler,
)
from backend.utils.telemetry import setup_telemetry

settings = get_settings()
setup_telemetry(level=settings.log_level, json_logs=settings.is_production)
logger = logging.getLogger("backend.main")

#: Exact HTTP paths exempted from TrustedHostMiddleware so container health
#: checks and Prometheus scrapes (which address the pod/container IP directly)
#: succeed under restrictive ALLOWED_HOSTS. Matched strictly as exact path strings
#: so path-traversal prefixes and WebSocket upgrades stay host-validated.
INFRASTRUCTURE_PROBE_PATHS: frozenset[str] = frozenset(
    {
        "/api/health",
        "/api/health/live",
        "/api/health/ready",
        "/api/metrics",
    }
)

UPLOAD_PATH = "/api/documents/upload"


class ProbeExemptTrustedHostMiddleware:
    """Wrap ``TrustedHostMiddleware`` while exempting exact HTTP probe paths."""

    def __init__(self, app: ASGIApp, allowed_hosts: Sequence[str]) -> None:
        self.app = app
        self._trusted_host = TrustedHostMiddleware(app, allowed_hosts=list(allowed_hosts))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope.get("type") == "http"
            and scope.get("path") in INFRASTRUCTURE_PROBE_PATHS
        ):
            await self.app(scope, receive, send)
            return
        await self._trusted_host(scope, receive, send)


@asynccontextmanager
async def application_lifespan(app: FastAPI):
    """Start services on boot and release them on shutdown."""
    current_settings = get_settings()
    logger.info(
        "Starting %s v%s (environment=%s)",
        current_settings.app_name,
        current_settings.version,
        current_settings.environment,
    )

    os.makedirs(current_settings.upload_directory, exist_ok=True)
    os.makedirs(current_settings.processed_files_directory, exist_ok=True)

    try:
        container = await initialize_services(app)
        # Here and not in initialize_services: maintenance scripts call that one
        # while this server may be processing documents.
        interrupted = await container.document_processor.fail_interrupted()
        if interrupted:
            logger.warning("Marked %s interrupted document(s) as failed", interrupted)
        await remove_chroma_folder(
            Path(current_settings.vector_store_path),
            container.document_repository,
            container.db_manager,
        )
    except Exception:
        # Startup failures must be loud. A half-initialized app that answers
        # health checks is worse than one that refuses to start.
        logger.exception("Startup failed")
        raise

    # Last thing before serving: the embedding model load runs in the
    # background, and a task started any earlier would be executed during the
    # awaits above instead of alongside the running server.
    start_background_model_load(container)

    logger.info("Startup complete; accepting connections")
    try:
        yield
    finally:
        logger.info("Shutting down")
        await cleanup_services(app)


def create_application() -> FastAPI:
    """Build the FastAPI application.

    Middleware order matters: Starlette runs ``add_middleware`` in LIFO order
    (last registered runs outermost), so we register innermost-first and
    outermost-last to produce execution order:
    ``[CorrelationId, SecurityHeaders, Metrics, CORS, UnhandledError,
    ProbeExemptTrustedHost, RateLimit, RequestBodyLimit]``.
    """
    current_settings = get_settings()
    application = FastAPI(
        title=current_settings.app_name,
        description=(
            "Upload documents, extract and index their contents, and ask "
            "questions answered with citations back to the source."
        ),
        version=current_settings.version,
        docs_url="/api/docs" if current_settings.docs_enabled else None,
        redoc_url="/api/redoc" if current_settings.docs_enabled else None,
        openapi_url="/api/openapi.json" if current_settings.docs_enabled else None,
        lifespan=application_lifespan,
    )

    application.add_middleware(
        RequestBodyLimitMiddleware,
        upload_path=UPLOAD_PATH,
        max_file_size=current_settings.max_file_size,
    )

    _install_rate_limiting(application, current_settings)

    # Host validation only helps when it is actually restrictive.
    if current_settings.allowed_hosts and "*" not in current_settings.allowed_hosts:
        application.add_middleware(
            ProbeExemptTrustedHostMiddleware,
            allowed_hosts=current_settings.allowed_hosts,
        )

    application.add_middleware(
        UnhandledErrorMiddleware, handler=unhandled_exception_handler
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=current_settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Correlation-ID",
            "X-Request-ID",
        ],
        expose_headers=["Retry-After", "X-Correlation-ID", "X-Response-Time-ms"],
    )

    if current_settings.metrics_enabled:
        application.add_middleware(MetricsMiddleware)

    application.add_middleware(
        SecurityHeadersMiddleware, hsts=current_settings.is_production
    )
    application.add_middleware(CorrelationIdMiddleware)

    application.include_router(api_router, prefix="/api")

    application.add_exception_handler(AppError, app_error_handler)
    application.add_exception_handler(Exception, unhandled_exception_handler)

    return application


def _install_rate_limiting(
    application: FastAPI, current_settings: Optional[Settings] = None
) -> None:
    """Attach per-client rate limiting.

    Uploads, chat and search get a tighter budget than plain reads because
    each one costs a document parse or an LLM inference.
    """
    active_settings = current_settings or get_settings()
    application.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=active_settings.rate_limit_per_minute,
        expensive_per_minute=active_settings.rate_limit_expensive_per_minute,
        expensive_paths=(
            UPLOAD_PATH,
            "/api/chat",
            "/api/search",
        ),
        # Polled by infrastructure on a fixed schedule; throttling these would
        # make a busy service look down.
        exempt_paths=tuple(sorted(INFRASTRUCTURE_PROBE_PATHS)),
    )
    logger.info(
        "Rate limiting enabled: %s req/min (%s req/min for upload, chat, search)",
        active_settings.rate_limit_per_minute,
        active_settings.rate_limit_expensive_per_minute,
    )


app = create_application()


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        # Binding all interfaces is required inside a container, where
        # localhost is not reachable from outside. Override with HOST when
        # running directly on a machine with other listeners.
        host=os.getenv("HOST", "0.0.0.0"),  # nosec B104
        port=int(os.getenv("PORT", "8000")),
        reload=settings.environment == "development",
        log_level=settings.log_level.lower(),
    )
