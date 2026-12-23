"""HTTP middleware: correlation IDs, security headers, metrics, and request limits.

``create_application`` in ``backend.main`` decides the order.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Callable, Optional

from fastapi import HTTPException, status
from fastapi.routing import iter_route_contexts
from starlette.datastructures import Headers
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import HTTPConnection, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.api.security import verified_subject
from backend.core.config import get_settings
from backend.observability.structured_logging import (
    correlation_id_var,
    request_path_var,
    user_id_var,
)

logger = logging.getLogger("backend.api.access")

CORRELATION_HEADER = "X-Correlation-ID"
REQUEST_ID_HEADER = "X-Request-ID"

#: Headers applied to every response. CSP is deliberately strict: this API
#: serves JSON and user-supplied files, never its own HTML.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-site",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), interest-cohort=()",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
        "img-src 'self' data:; style-src 'unsafe-inline'"
    ),
}

#: The one exception to "never its own HTML". FastAPI serves Swagger UI and
#: ReDoc as HTML that pulls its script and stylesheet from jsdelivr, so these
#: pages get a CSP scoped to exactly what they load.
_DOCS_CSP = (
    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
    "script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
    "style-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "font-src 'self' https://cdn.jsdelivr.net; "
    "connect-src 'self'; worker-src 'self' blob:"
)

#: Suffixes of the documentation routes. Matched against the path so a
#: deployment that remounts the app under a prefix keeps working.
_DOCS_PATH_SUFFIXES = ("/docs", "/redoc", "/docs/oauth2-redirect")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Attach a correlation ID to every request, log, and response.

    An inbound ``X-Correlation-ID`` (or ``X-Request-ID``) is honoured so a
    trace can span the browser and the API; otherwise one is generated.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        correlation_id = (
            request.headers.get(CORRELATION_HEADER)
            or request.headers.get(REQUEST_ID_HEADER)
            or str(uuid.uuid4())
        )
        # Bound so a hostile client cannot write unbounded data into our logs.
        correlation_id = correlation_id[:128]

        request.state.correlation_id = correlation_id
        correlation_token = correlation_id_var.set(correlation_id)
        path_token = request_path_var.set(request.url.path)

        started = time.perf_counter()
        try:
            response = await call_next(request)

            duration_ms = (time.perf_counter() - started) * 1000
            response.headers[CORRELATION_HEADER] = correlation_id
            response.headers["X-Response-Time-ms"] = f"{duration_ms:.1f}"

            logger.info(
                "%s %s -> %s (%.1fms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
                extra={
                    "http_method": request.method,
                    "http_path": request.url.path,
                    "http_status": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )
            return response
        finally:
            correlation_id_var.reset(correlation_token)
            request_path_var.reset(path_token)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply standard hardening headers to every response."""

    def __init__(self, app: ASGIApp, hsts: bool = False):
        super().__init__(app)
        # HSTS is only meaningful over TLS and actively harmful on a plain-HTTP
        # local run, so it is opt-in and enabled for production only.
        self.hsts = hsts

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
        if request.url.path.rstrip("/").endswith(_DOCS_PATH_SUFFIXES):
            response.headers["Content-Security-Policy"] = _DOCS_CSP
        if self.hsts:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response


class MetricsMiddleware(BaseHTTPMiddleware):
    """Record request counts and latency into the Prometheus registry.

    Uses the route *template* (``/api/documents/{document_id}/status``) rather
    than the concrete path, so document IDs do not explode metric cardinality.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        from backend.observability.metrics import get_metrics

        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration = time.perf_counter() - started
            try:
                get_metrics().record_request(
                    method=request.method,
                    endpoint=self._route_template(request),
                    status_code=status_code,
                    duration_seconds=duration,
                )
            except Exception as exc:  # pragma: no cover - metrics must never 500
                logger.debug("Failed to record request metrics: %s", exc)

    @staticmethod
    def _route_template(request: Request) -> str:
        """The full template of the route this request is for, or "unmatched".

        Looked up in the application's routes. The matched route in the request
        scope lacks the prefixes it was included with, and a request refused
        before routing, by the rate limiter for one, has none at all.
        """
        wrong_method = None
        for route in iter_route_contexts(request.app.routes):
            match, _ = route.matches(request.scope)
            if match == Match.FULL:
                return route.path or "unmatched"
            if match == Match.PARTIAL:
                wrong_method = wrong_method or route.path
        return wrong_method or "unmatched"


class UnhandledErrorMiddleware:
    """Answer an unhandled exception from inside the other middleware.

    Starlette calls the handler registered for ``Exception`` outside all of
    them, where the response gets no security or CORS headers and the log line
    no correlation ID. That handler stays as the net for an error raised by the
    outer middleware, or after the response has started.
    """

    def __init__(self, app: ASGIApp, handler: Callable):
        self.app = app
        self.handler = handler

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if response_started:
                raise
            response = await self.handler(Request(scope), exc)
            await response(scope, receive, send)


#: Multipart boundaries and part headers around the largest accepted file.
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024

#: Cap for every request that is not an upload. The largest legitimate one is
#: the text sent to ``/api/documents/{id}/index``.
MAX_BODY_BYTES = 10 * 1024 * 1024


class RequestBodyLimitMiddleware:
    """Refuse a request body before it is stored.

    FastAPI reads the whole body, and spools an upload to a temporary file,
    before it runs the route's authentication and size checks. So an upload
    without a valid token is answered 401 with its body unread, and any body
    over its cap 413: at once when ``Content-Length`` says so, otherwise at the
    chunk that passes the cap.
    """

    def __init__(self, app: ASGIApp, upload_path: str, max_file_size: int):
        self.app = app
        self.upload_path = upload_path
        self.max_file_size = max_file_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        is_upload = scope["path"] == self.upload_path and scope["method"] == "POST"
        if (
            is_upload
            and get_settings().require_authentication
            and verified_subject(HTTPConnection(scope)) is None
        ):
            refusal = HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated. Supply a valid 'Authorization: Bearer' token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
            await self._refuse(refusal, scope, receive, send)
            return

        if is_upload:
            limit = self.max_file_size + _MULTIPART_OVERHEAD_BYTES
            advertised = self.max_file_size
        else:
            limit = advertised = MAX_BODY_BYTES
        too_large = HTTPException(
            status_code=413,
            detail=f"Request exceeds the maximum size of {advertised / 1024**2:g}MB.",
        )

        # The server has already refused a value that is not a number.
        if int(Headers(scope=scope).get("content-length", 0)) > limit:
            await self._refuse(too_large, scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                # FastAPI passes an HTTPException on; the parser drops its file.
                raise too_large
            return message

        await self.app(scope, limited_receive, send)

    @staticmethod
    async def _refuse(
        error: HTTPException, scope: Scope, receive: Receive, send: Send
    ) -> None:
        response = JSONResponse(
            {"detail": error.detail}, status_code=error.status_code, headers=error.headers
        )
        await response(scope, receive, send)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Fixed-window per-client rate limiting.

    Document processing and LLM inference are the most expensive things this
    service does, and one client must not be able to occupy the worker.

    Scope: counters live in this process, so with N replicas the effective
    limit is N x the configured value. That is the same guarantee slowapi's
    default in-memory backend gives. For a hard global limit, enforce it at
    the ingress/gateway or move the counters to Redis.
    """

    def __init__(
        self,
        app: ASGIApp,
        requests_per_minute: int,
        expensive_per_minute: int,
        expensive_paths: tuple = (),
        exempt_paths: tuple = (),
    ):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.expensive_per_minute = expensive_per_minute
        self.expensive_paths = expensive_paths
        self.exempt_paths = exempt_paths
        # bucket key -> (window_start_epoch_minute, count)
        self._buckets: dict = {}

    def _client_key(self, request: Request) -> str:
        """Identify the caller by verified subject, otherwise by peer address.

        Sign-in always counts against the address: whoever is guessing a
        password must not get a second budget from an account they hold.

        ``X-Forwarded-For`` is not read here, because any client can send it.
        Behind a proxy, set ``FORWARDED_ALLOW_IPS`` to the proxy's address: the
        ASGI server then replaces the peer address with the forwarded one.
        """
        subject: Optional[str] = None
        if not request.url.path.startswith("/api/auth/"):
            subject = verified_subject(request)
        if subject is not None:
            return f"user:{subject}"
        return f"ip:{request.client.host if request.client else 'unknown'}"

    def _limit_for(self, path: str) -> int:
        if any(path.startswith(prefix) for prefix in self.expensive_paths):
            return self.expensive_per_minute
        return self.requests_per_minute

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if path in self.exempt_paths:
            return await call_next(request)

        limit = self._limit_for(path)
        window = int(time.time() // 60)
        bucket = "expensive" if limit == self.expensive_per_minute else "default"
        key = f"{self._client_key(request)}|{bucket}"

        stored_window, count = self._buckets.get(key, (window, 0))
        if stored_window != window:
            stored_window, count = window, 0

        count += 1
        self._buckets[key] = (stored_window, count)

        # Opportunistic sweep so the dictionary cannot grow without bound.
        if len(self._buckets) > 10_000:
            self._buckets = {k: v for k, v in self._buckets.items() if v[0] >= window - 1}

        if count > limit:
            retry_after = 60 - int(time.time() % 60)
            logger.warning(
                "Rate limit exceeded for %s on %s (%s/%s)", key, path, count, limit
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": "RateLimitExceeded",
                    "message": (
                        f"Rate limit of {limit} requests/minute exceeded. "
                        f"Retry in {retry_after}s."
                    ),
                    "details": {"limit_per_minute": limit},
                },
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, limit - count))
        return response


def bind_user_to_logs(user_id: str) -> None:
    """Attach ``user_id`` to the logging context for the current request."""
    user_id_var.set(user_id)
