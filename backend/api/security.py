"""Request authentication and authorization.

``AuthService`` mints and verifies tokens; the dependencies here attach the
identity to a request, and every protected route needs one of them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.security.utils import get_authorization_scheme_param
from starlette.requests import HTTPConnection

from backend.api.dependencies import get_auth_service
from backend.core.config import get_settings
from backend.services.auth_service import AuthService

logger = logging.getLogger(__name__)

#: ``auto_error=False``: the routes answer 401 with WWW-Authenticate themselves.
bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token")

#: Identity used when authentication is explicitly disabled for local runs.
ANONYMOUS_USER_ID = "local-dev-user"


@dataclass(frozen=True)
class CurrentUser:
    """The authenticated principal for a request."""

    user_id: str
    username: str
    roles: List[str]
    is_anonymous: bool = False


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def verified_subject(connection: HTTPConnection) -> Optional[str]:
    """Return the subject of the caller's bearer token, or ``None`` without a valid one.

    For middleware, which decides before the route and its dependencies run. It
    checks the signature and the expiry and reads no database.
    """
    scheme, token = get_authorization_scheme_param(
        connection.headers.get("Authorization")
    )
    container = getattr(connection.app.state, "container", None)
    if scheme.lower() != "bearer" or not token or container is None:
        return None
    payload = container.auth_service.verify_token(token)
    return (payload or {}).get("sub") or None


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    auth_service: AuthService = Depends(get_auth_service),
) -> CurrentUser:
    """Resolve the caller's identity, or reject the request.

    When ``REQUIRE_AUTHENTICATION=false`` (development convenience, refused in
    production by the settings validator) a stable anonymous principal is
    returned so ownership scoping still behaves consistently.
    """
    settings = get_settings()

    if not settings.require_authentication:
        return CurrentUser(
            user_id=ANONYMOUS_USER_ID,
            username="local",
            roles=["user"],
            is_anonymous=True,
        )

    if credentials is None or not credentials.credentials:
        raise _unauthorized("Not authenticated. Supply an 'Authorization: Bearer' token.")

    payload = auth_service.verify_token(credentials.credentials)
    if payload is None:
        raise _unauthorized("Invalid or expired token.")

    user_id = payload.get("sub")
    if not user_id:
        raise _unauthorized("Token is missing a subject claim.")

    return CurrentUser(
        user_id=user_id,
        username=payload.get("username", user_id),
        roles=list(payload.get("roles", [])),
    )
