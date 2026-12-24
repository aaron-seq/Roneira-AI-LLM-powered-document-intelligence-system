"""Values that Python's JSON parser takes, but JSON or a database does not."""

import json

import pytest

ROUTES = {
    "/api/chat": {"message": "Hello"},
    "/api/search": {"query": "Hello"},
    "/api/feedback": {"message_id": "m", "is_positive": True},
    "/api/documents/some-id/index": {"content": "Hello"},
}


def _post(client, headers, path, extra):
    """Send ``extra`` as it is written, because ``json.dumps`` would escape it."""
    body = json.dumps(ROUTES[path])[:-1] + f", {extra}}}"
    return client.post(
        path, headers={**headers, "Content-Type": "application/json"}, content=body
    )


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize(
    "value", ["NaN", "-Infinity", "1e999", '[{"a": NaN}]', r'"\ud800"']
)
def test_a_value_that_is_not_json_is_refused(client, auth_headers, path, value):
    response = _post(client, auth_headers, path, f'"extra": {value}')
    assert response.status_code == 422
    assert "not allowed" in response.json()["detail"][0]["ctx"]["error"]


@pytest.mark.parametrize(("levels", "status"), [(15, 404), (30, 422), (200_000, 422)])
def test_deeply_nested_values_are_refused(client, auth_headers, levels, status):
    """They could be stored, but a search that returns them would fail."""
    value = '{"a":' * levels + "1" + "}" * levels
    path = "/api/documents/some-id/index"
    response = _post(client, auth_headers, path, f'"metadata": {value}')
    assert response.status_code == status, response.text


def test_a_pair_of_surrogates_is_a_character(client, auth_headers):
    """JSON may write a character outside the basic plane this way."""
    response = _post(client, auth_headers, "/api/search", r'"query": "\ud83e\udd93"')
    assert response.status_code == 200
    assert response.json()["query"] == "\N{ZEBRA FACE}"


def test_a_nul_character_is_taken_out(client, auth_headers):
    """PostgreSQL has no such character."""
    response = _post(client, auth_headers, "/api/search", r'"query": "ze\u0000bra"')
    assert response.json()["query"] == "zebra"


def test_no_document_has_a_nul_character_in_a_query(client, auth_headers):
    response = client.get(
        "/api/documents/compare?left=a%00b&right=c", headers=auth_headers
    )
    assert (response.status_code, response.json()) == (404, {"detail": "Not found"})


@pytest.mark.parametrize("path", ["", "/status", "/source"])
def test_no_document_has_a_nul_character_in_its_id(client, auth_headers, path):
    response = client.get(f"/api/documents/a%00b{path}", headers=auth_headers)
    assert (response.status_code, response.json()) == (404, {"detail": "Not found"})
