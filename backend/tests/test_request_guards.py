"""Rate-limit identity."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from backend.api.middleware import RateLimitMiddleware
from backend.services.auth_service import AuthService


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
