"""A route that refuses values which are not JSON or cannot be stored."""

import json
from typing import Any, Callable, Coroutine

from fastapi import HTTPException, Request, Response, status
from fastapi.routing import APIRoute


class _StrictRequest(Request):
    async def json(self) -> Any:
        value = _without_nul(await super().json())
        try:
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        except ValueError:
            # FastAPI answers this error with 422.
            raise json.JSONDecodeError(
                "NaN, Infinity and unpaired surrogates are not allowed", "", 0
            ) from None
        return value


class StrictRoute(APIRoute):
    """Checks a request before the values in it reach the database.

    Python's JSON parser accepts NaN, Infinity and unpaired surrogates. They
    cannot be stored or sent back. PostgreSQL also has no NUL character, so it is
    taken out of texts, and no path with one exists.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def checked(request: Request) -> Response:
            if "\x00" in request.scope["path"]:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
            return await handle(_StrictRequest(request.scope, request.receive))

        return checked


def _without_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_without_nul(item) for item in value]
    if isinstance(value, dict):
        return {_without_nul(key): _without_nul(item) for key, item in value.items()}
    return value
