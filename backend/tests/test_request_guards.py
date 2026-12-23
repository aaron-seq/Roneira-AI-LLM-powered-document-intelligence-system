"""Rate-limit identity, request-body limits, and the answer to an unhandled error."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from backend.api.middleware import RateLimitMiddleware
from backend.core.config import get_settings
from backend.services.auth_service import AuthService

UPLOAD_PATH = "/api/documents/upload"


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class TestRateLimitIdentity:
    LIMIT = 3

    @pytest.fixture
    def auth_service(self) -> AuthService:
        return AuthService(users={})

    @pytest.fixture
    def limited_app(self, auth_service) -> Starlette:
        app = Starlette(
            routes=[
                Route(path, lambda request: PlainTextResponse("ok"))
                for path in ("/api/documents", "/api/auth/token", "/api/auth/login")
            ]
        )
        app.add_middleware(
            RateLimitMiddleware,
            requests_per_minute=self.LIMIT,
            expensive_per_minute=1,
        )
        app.state.container = SimpleNamespace(auth_service=auth_service)
        return app

    @pytest.fixture(autouse=True)
    def frozen_clock(self, monkeypatch):
        """Keep every request of a test in one rate-limit window."""
        monkeypatch.setattr("backend.api.middleware.time.time", lambda: 1_000_000_000.0)

    @staticmethod
    def _token(auth_service: AuthService, subject: str, **claims) -> str:
        return auth_service.create_access_token({"sub": subject, **claims})

    def test_unverified_tokens_share_the_budget_of_their_address(self, limited_app):
        client = TestClient(limited_app)
        statuses = [
            client.get("/api/documents", headers=_bearer(f"junk-{n}")).status_code
            for n in range(self.LIMIT + 1)
        ]
        assert statuses == [200] * self.LIMIT + [429]
        assert client.get("/api/documents").status_code == 429

    def test_a_verified_subject_has_one_budget_across_addresses_and_tokens(
        self, limited_app, auth_service
    ):
        statuses = [
            TestClient(limited_app, client=(f"192.0.2.{n}", 1000))
            .get(
                "/api/documents",
                headers=_bearer(self._token(auth_service, "alice", username=f"n{n}")),
            )
            .status_code
            for n in range(self.LIMIT + 1)
        ]
        assert statuses == [200] * self.LIMIT + [429]

        bob = _bearer(self._token(auth_service, "bob"))
        client = TestClient(limited_app, client=("192.0.2.0", 1000))
        assert client.get("/api/documents", headers=bob).status_code == 200

    @pytest.mark.parametrize("path", ["/api/auth/token", "/api/auth/login"])
    def test_sign_in_is_counted_per_address_even_with_a_verified_token(
        self, limited_app, auth_service, path
    ):
        client = TestClient(limited_app)
        statuses = [
            client.get(
                path, headers=_bearer(self._token(auth_service, f"user-{n}"))
            ).status_code
            for n in range(self.LIMIT + 1)
        ]
        assert statuses == [200] * self.LIMIT + [429]

        elsewhere = TestClient(limited_app, client=("192.0.2.9", 1000))
        assert elsewhere.get(path).status_code == 200

    def test_a_forwarded_header_from_an_untrusted_peer_changes_nothing(self, limited_app):
        client = TestClient(limited_app)
        statuses = [
            client.get(
                "/api/documents", headers={"X-Forwarded-For": f"203.0.113.{n}"}
            ).status_code
            for n in range(self.LIMIT + 1)
        ]
        assert statuses[-1] == 429

    def test_no_token_is_kept_or_logged(self, limited_app, auth_service, caplog):
        client = TestClient(limited_app)
        tokens = ["junk-token", self._token(auth_service, "alice")]
        with caplog.at_level(logging.DEBUG):
            for token in tokens:
                for _ in range(self.LIMIT + 1):
                    client.get("/api/documents", headers=_bearer(token))

        layer = limited_app.middleware_stack
        while not isinstance(layer, RateLimitMiddleware):
            layer = layer.app
        assert "Rate limit exceeded" in caplog.text
        for token in tokens:
            assert token not in caplog.text
            assert token not in str(layer._buckets)


class _Body:
    """An ASGI ``receive`` that counts how much of a body the app takes."""

    def __init__(self, size: int, prefix: bytes = b"", chunk_size: int = 1 << 20):
        self.left = size
        self.prefix = prefix
        self.chunk_size = chunk_size
        self.taken = 0

    async def __call__(self) -> dict:
        chunk = self.prefix or b"a" * min(self.chunk_size, self.left)
        self.prefix = b""
        self.left -= len(chunk)
        self.taken += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": self.left > 0}


def _send(app, path, body, headers, method="POST"):
    """Drive the ASGI app directly, where the reading of the body can be seen."""
    messages = []

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("192.0.2.1", 1234),
        "server": ("testserver", 80),
    }
    asyncio.run(asyncio.wait_for(app(scope, body, send), 60))
    start = next(m for m in messages if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in messages)
    response_headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return start["status"], response_headers, json.loads(payload)


MULTIPART_PREFIX = (
    b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n'
    b"Content-Type: text/plain\r\n\r\n"
)
MULTIPART = {"Host": "testserver", "Content-Type": "multipart/form-data; boundary=x"}
JSON = {"Host": "testserver", "Content-Type": "application/json"}


class TestRequestBodyLimits:
    @pytest.mark.parametrize("token", [None, "junk"])
    def test_an_upload_without_a_valid_token_is_refused_unread(self, client, app, token):
        body = _Body(5 << 20, prefix=MULTIPART_PREFIX)
        headers = {**MULTIPART, "Content-Length": str(5 << 20)}
        if token:
            headers |= _bearer(token)

        status, response_headers, payload = _send(app, UPLOAD_PATH, body, headers)

        assert status == 401
        assert body.taken == 0
        assert response_headers["www-authenticate"] == "Bearer"
        assert response_headers["x-content-type-options"] == "nosniff"
        assert payload["detail"]

    def test_an_upload_declared_over_the_cap_is_refused_unread(
        self, client, app, auth_headers
    ):
        size = get_settings().max_file_size + (2 << 20)
        body = _Body(size, prefix=MULTIPART_PREFIX)
        headers = {**MULTIPART, **auth_headers, "Content-Length": str(size)}

        status, response_headers, payload = _send(app, UPLOAD_PATH, body, headers)

        assert status == 413
        assert body.taken == 0
        assert response_headers["x-correlation-id"]
        assert "50" in payload["detail"]

    def test_an_upload_without_a_declared_size_is_cut_off_at_the_cap(
        self, client, app, auth_headers
    ):
        cap = get_settings().max_file_size + (1 << 20)
        body = _Body(4 * cap, prefix=MULTIPART_PREFIX)

        status, _, payload = _send(app, UPLOAD_PATH, body, {**MULTIPART, **auth_headers})

        assert status == 413
        assert body.taken <= cap + body.chunk_size
        assert "50" in payload["detail"]

    @pytest.mark.parametrize("declared", [True, False])
    def test_other_bodies_have_a_smaller_cap(self, client, app, auth_headers, declared):
        size = 40 << 20
        body = _Body(size)
        headers = {**JSON, **auth_headers}
        if declared:
            headers["Content-Length"] = str(size)

        status, _, _ = _send(app, "/api/search", body, headers)

        assert status == 413
        assert body.taken == 0 if declared else body.taken <= 11 << 20

    def test_a_file_of_exactly_the_maximum_size_reaches_the_file_check(
        self, client, auth_headers, monkeypatch
    ):
        """The multipart framing must not count against the documented limit."""
        size = get_settings().max_file_size
        response = client.post(
            UPLOAD_PATH,
            headers=auth_headers,
            files={"file": ("a.exe", b"a" * size, "application/octet-stream")},
        )
        assert response.status_code == 400

    def test_authentication_turned_off_needs_no_token(self, client, app, monkeypatch):
        monkeypatch.setattr(get_settings(), "require_authentication", False)
        response = client.post(
            UPLOAD_PATH, files={"file": ("a.exe", b"abc", "application/octet-stream")}
        )
        assert response.status_code == 400


class TestUnhandledError:
    ORIGIN = "https://app.example.com"

    @pytest.fixture
    def failing_client(self, workspace, monkeypatch):
        from backend.core.config import reload_settings
        from backend.main import create_application

        monkeypatch.setenv("ALLOWED_ORIGINS", self.ORIGIN)
        reload_settings()
        app = create_application()

        @app.get("/api/boom")
        async def boom():
            raise RuntimeError("the internal reason")

        yield TestClient(app, raise_server_exceptions=False)
        monkeypatch.undo()
        reload_settings()

    def _get(self, client):
        return client.get(
            "/api/boom", headers={"Origin": self.ORIGIN, "X-Correlation-ID": "find-me"}
        )

    def test_it_carries_the_headers_of_every_other_response(self, failing_client):
        response = self._get(failing_client)

        assert response.status_code == 500
        assert response.headers["X-Correlation-ID"] == "find-me"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert "default-src 'none'" in response.headers["Content-Security-Policy"]
        assert response.headers["Access-Control-Allow-Origin"] == self.ORIGIN

    def test_its_body_stays_generic(self, failing_client):
        response = self._get(failing_client)

        assert response.json()["error"] == "InternalServerError"
        assert response.json()["correlation_id"] == "find-me"
        assert "internal reason" not in response.text
