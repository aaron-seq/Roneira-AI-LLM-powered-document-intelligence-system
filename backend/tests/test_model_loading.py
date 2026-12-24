"""Models that are on this machine load without waiting for huggingface.co."""

import socket
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from backend.services import embedding_service, reranking
from backend.services.embedding_service import load_model


class FakeModel:
    """Notes how it was asked to load, and is cached or not."""

    cached = True
    calls: list = []

    def __init__(self, name, local_files_only=False):
        type(self).calls.append(local_files_only)
        if local_files_only and not self.cached:
            raise OSError("not in the cache")


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(FakeModel, "calls", [])
    return FakeModel


@pytest.mark.parametrize(
    "answers, cached, expected",
    [
        # The library then looks for a newer version, as it always did.
        ([True], True, [False]),
        ([True], False, [False]),
        # Asking the hub would only add minutes of retries.
        ([False], True, [True]),
        # It was only slow, so the model can still be downloaded.
        ([False, True], False, [True, False]),
    ],
)
def test_cached_files_are_used_when_the_hub_does_not_answer(
    monkeypatch, model, answers, cached, expected
):
    monkeypatch.setattr(
        embedding_service, "_hub_answers", lambda timeout=3: answers.pop(0)
    )
    monkeypatch.setattr(model, "cached", cached)

    load_model(model, "some-model")

    assert model.calls == expected
    assert answers == []


def test_a_missing_model_does_not_wait_for_a_hub_that_never_answers(monkeypatch, model):
    """The library would try each file again and again, for a quarter of an hour."""
    monkeypatch.setattr(embedding_service, "_hub_answers", lambda timeout=3: False)
    monkeypatch.setattr(model, "cached", False)

    with pytest.raises(OSError, match="not in the cache"):
        load_model(model, "some-model")

    assert model.calls == [True]


def test_a_hub_that_refuses_connections_does_not_answer(monkeypatch):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        endpoint = f"http://127.0.0.1:{unused.getsockname()[1]}"
    monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", endpoint)

    assert embedding_service._hub_answers() is False


@pytest.mark.parametrize(
    "status, answers", [(200, True), (404, True), (429, False), (503, False)]
)
def test_a_front_page_is_not_enough(monkeypatch, status, answers):
    """The files decide, or a cached model would wait for a hub in trouble."""

    def head(url, timeout):
        path = urlsplit(url).path
        return SimpleNamespace(status_code=status if len(path) > 1 else 200)

    monkeypatch.setattr(
        "huggingface_hub.utils.get_session", lambda: SimpleNamespace(head=head)
    )
    assert embedding_service._hub_answers() is answers


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["embedding", "reranker"])
async def test_both_models_load_this_way(monkeypatch, service):
    asked = []

    def record(model_class, name):
        asked.append(name)
        raise OSError("stop here")

    monkeypatch.setattr(embedding_service, "_load_sentence_transformers", lambda: True)
    monkeypatch.setattr(reranking, "_load_cross_encoder", lambda: True)
    monkeypatch.setattr(embedding_service, "load_model", record)
    monkeypatch.setattr(reranking, "load_model", record, raising=False)

    if service == "embedding":
        loader = embedding_service.EmbeddingService("a-model", require_real_model=False)
    else:
        loader = reranking.Reranker("a-model")
    await loader.initialize()

    assert asked == ["a-model"]


@pytest.mark.parametrize("service", ["embedding", "reranker"])
async def test_health_names_the_error_but_not_what_it_says(monkeypatch, caplog, service):
    """Everyone can read the health page. The error can hold paths and addresses."""

    def fail(*_):
        raise OSError("no file at /srv/private/models")

    monkeypatch.setattr(embedding_service, "_load_sentence_transformers", lambda: True)
    monkeypatch.setattr(reranking, "_load_cross_encoder", lambda: True)
    monkeypatch.setattr(embedding_service, "load_model", fail)
    monkeypatch.setattr(reranking, "load_model", fail)

    if service == "embedding":
        loader = embedding_service.EmbeddingService("a-model")
    else:
        loader = reranking.Reranker("a-model")
    await loader.initialize()

    assert loader.degraded_reason == (
        "could not load 'a-model' (OSError, see the server log)"
    )
    assert "OSError: no file at /srv/private/models" in caplog.text
