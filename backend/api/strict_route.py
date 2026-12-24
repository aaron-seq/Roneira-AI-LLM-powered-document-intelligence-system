"""A route that refuses values which are not JSON or cannot be stored."""

import json
from typing import Any, Callable, Coroutine

from fastapi import HTTPException, Request, Response, status
from fastapi.routing import APIRoute

#: Lists and objects inside each other. No request needs more, and a reply that
#: repeats what was sent could not be written with far more.
MAX_DEPTH = 20


class _StrictRequest(Request):
    async def json(self) -> Any:
        try:
            value = _without_nul(await super().json())
        except RecursionError:
            # The parser gives up first. How deep it goes depends on the Python version.
            raise _too_deep() from None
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
    taken out of texts, and nothing has an address with one.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def checked(request: Request) -> Response:
            address = [request.scope["path"], *request.query_params.values()]
            if any("\x00" in part for part in address):
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
            return await handle(_StrictRequest(request.scope, request.receive))

        return checked


def _too_deep() -> json.JSONDecodeError:
    return json.JSONDecodeError("Values are nested too deeply", "", 0)


def _without_nul(value: Any, depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        raise _too_deep()
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_without_nul(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            _without_nul(key): _without_nul(item, depth + 1)
            for key, item in value.items()
        }
    return value
