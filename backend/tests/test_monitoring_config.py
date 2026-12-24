"""The shipped dashboard and alerts must query what the application emits.

A panel over a metric nothing records looks the same as a healthy, idle
service. So these tests use the application, read ``/api/metrics``, and look
for every metric, label and label value the monitoring files ask for.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, List, NamedTuple, Set, Tuple

import httpx
import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from backend.api.middleware import MetricsMiddleware, RateLimitMiddleware
from backend.api.routers import api_router
from backend.services.embedding_service import EmbeddingCache
from backend.tests.test_text_extraction import _wait

DEPLOYMENT = Path(__file__).resolve().parents[2] / "deployment"
DASHBOARD = DEPLOYMENT / "grafana/dashboards/roneira-overview.json"
DATASOURCES = DEPLOYMENT / "grafana/provisioning/datasources/prometheus.yml"
ALERTS = DEPLOYMENT / "prometheus/rules/alerts.yml"
PROMETHEUS = DEPLOYMENT / "prometheus/prometheus.yml"
COMPOSE = DEPLOYMENT.parent / "docker-compose.yml"

#: Label values that only a failure produces, so a normal run need not show them.
FAILURE_VALUES = {("status", "5..")}


class Query(NamedTuple):
    """Where a query comes from, what it asks, and which labels it displays."""

    source: str
    expression: str
    shown_labels: Tuple[str, ...]


def _dashboard() -> Dict:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def _queries() -> List[Query]:
    queries = [
        Query(
            panel["title"],
            target["expr"],
            tuple(re.findall(r"{{\s*(\w+)\s*}}", target.get("legendFormat", ""))),
        )
        for panel in _dashboard()["panels"]
        for target in panel["targets"]
    ]
    for group in yaml.safe_load(ALERTS.read_text(encoding="utf-8"))["groups"]:
        for rule in group["rules"]:
            text = " ".join(rule["annotations"].values())
            queries.append(
                Query(
                    rule["alert"],
                    rule["expr"],
                    tuple(re.findall(r"\$labels\.(\w+)", text)),
                )
            )
    return [query for query in queries if "roneira_" in query.expression]


@pytest.fixture(scope="module")
def ollama(client) -> Iterator[Dict[str, object]]:
    """Give the running application a stand-in Ollama for this module."""
    llm = client.app.state.container.llm_service
    reply: Dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            models = [{"name": llm.settings.ollama_model}]
            return httpx.Response(200, json={"models": models})
        if isinstance(reply["next"], Exception):
            raise reply["next"]
        return reply["next"]  # type: ignore[return-value]

    saved = {
        name: getattr(llm, name)
        for name in (
            "client",
            "is_initialized",
            "_runtime_degraded",
            "_degraded_reason",
            "_next_probe_at",
        )
    }
    llm.client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handle)
    )
    llm.is_initialized = True
    llm._runtime_degraded = False
    yield reply
    for name, value in saved.items():
        setattr(llm, name, value)


def _samples(client) -> Dict[str, List[Dict[str, str]]]:
    """Every sample name the application emits, with its label sets."""
    samples: Dict[str, List[Dict[str, str]]] = {}
    for family in text_string_to_metric_families(client.get("/api/metrics").text):
        for sample in family.samples:
            samples.setdefault(sample.name, []).append(sample.labels)
    return samples


def _value(client, name: str, **labels: str) -> float:
    for family in text_string_to_metric_families(client.get("/api/metrics").text):
        for sample in family.samples:
            if sample.name == name and labels.items() <= sample.labels.items():
                return sample.value
    return 0.0


def _chat(client, headers) -> None:
    response = client.post(
        "/api/chat", headers=headers, json={"message": "When is the renewal date?"}
    )
    assert response.status_code == 200, response.text


@pytest.fixture(scope="module")
def emitted(client, auth_headers, ollama) -> Dict[str, List[Dict[str, str]]]:
    """Use the application once in every way the dashboard describes."""
    generated = httpx.Response(
        200,
        json={
            "response": "It is 31 March 2026.",
            "prompt_eval_count": 21,
            "eval_count": 9,
        },
    )
    ollama["next"] = generated

    def upload(name: str, content: bytes) -> str:
        response = client.post(
            "/api/documents/upload", headers=auth_headers, files={"file": (name, content)}
        )
        assert response.status_code == 202, response.text
        document_id = response.json()["document_id"]
        _wait(client, auth_headers, document_id)
        return document_id

    created = [
        upload("terms.txt", b"The renewal date is 31 March 2026."),
        upload("broken.pdf", b"%PDF-1.4\nnot a real document"),
    ]

    _chat(client, auth_headers)
    ollama["next"] = httpx.Response(500, text="out of memory")
    _chat(client, auth_headers)
    ollama["next"] = generated
    client.app.state.container.llm_service._runtime_degraded = False

    # The search has nothing to find once the documents are gone.
    for document_id in created:
        client.delete(f"/api/documents/{document_id}", headers=auth_headers)
    client.post("/api/search", headers=auth_headers, json={"query": "xylophone quartz"})

    # Only a search model uses the cache, and a test machine may not have one. The
    # second search finds the vector of the first there.
    embeddings = client.app.state.container.retrieval_service.embedding_service
    model = SimpleNamespace(encode=lambda texts, **_: np.ones((len(texts), 384)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(embeddings, "model", model)
        patch.setattr(embeddings, "cache", EmbeddingCache())
        document_id = upload("vectors.txt", b"Quartz is a mineral.")
        for _ in range(2):
            client.post("/api/search", headers=auth_headers, json={"query": "quartz"})
        client.delete(f"/api/documents/{document_id}", headers=auth_headers)

    return _samples(client)


class TestMonitoringFilesMatchTheApplication:
    def test_every_panel_uses_the_provisioned_datasource(self):
        (datasource,) = yaml.safe_load(DATASOURCES.read_text(encoding="utf-8"))[
            "datasources"
        ]
        assert {panel["datasource"]["uid"] for panel in _dashboard()["panels"]} == {
            datasource.get("uid")
        }

    def test_times_are_shown_in_the_unit_they_are_recorded_in(self):
        for panel in _dashboard()["panels"]:
            if any("_seconds" in target["expr"] for target in panel["targets"]):
                assert panel["fieldConfig"]["defaults"]["unit"] == "s", panel["title"]

    def test_the_alert_rules_reach_the_prometheus_container(self):
        prometheus = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"][
            "prometheus"
        ]
        config = yaml.safe_load(PROMETHEUS.read_text(encoding="utf-8"))
        mounted = {volume.split(":")[1] for volume in prometheus["volumes"]}
        assert {str(Path(pattern).parent) for pattern in config["rule_files"]} <= mounted

    @pytest.mark.parametrize("query", _queries(), ids=lambda q: q.source)
    def test_every_query_asks_for_something_the_application_emits(self, emitted, query):
        selectors = re.findall(r"(roneira_\w+)(?:{([^}]*)})?", query.expression)
        assert selectors
        grouped: Set[str] = {
            name.strip()
            for names in re.findall(r"by\s*\(([^)]*)\)", query.expression)
            for name in names.split(",")
        }
        if "sum" in query.expression:
            # A label that is shown but not grouped by has been summed away.
            assert set(query.shown_labels) <= grouped

        for name, matchers in selectors:
            assert name in emitted, f"{name} is never emitted"
            available = emitted[name]
            for label in grouped | set(query.shown_labels):
                assert any(label in sample for sample in available), (
                    f"{name} has no label {label}"
                )
            for label, operator, value in re.findall(
                r'(\w+)\s*(=~|!=|=)\s*"([^"]*)"', matchers
            ):
                assert any(label in sample for sample in available)
                if operator == "!=" or (label, value) in FAILURE_VALUES:
                    continue
                pattern = value if operator == "=~" else re.escape(value)
                assert any(
                    re.fullmatch(pattern, sample[label]) for sample in available
                ), f"{name} never has {label}={value}"


class TestWhatIsRecorded:
    def test_generation_records_its_outcome_tokens_and_time(
        self, client, auth_headers, ollama, emitted
    ):
        def outcomes():
            return {
                status: _value(client, "roneira_llm_requests_total", status=status)
                for status in ("success", "error", "timeout")
            }

        def tokens(kind):
            return _value(client, "roneira_llm_tokens_total", type=kind)

        llm = client.app.state.container.llm_service
        before, prompt, completion = outcomes(), tokens("prompt"), tokens("completion")

        ollama["next"] = httpx.Response(
            200, json={"response": "Yes.", "prompt_eval_count": 5, "eval_count": 2}
        )
        client.portal.call(llm.generate_chat_response, "Is it signed?")
        # Ollama leaves the prompt count out when the prompt was cached.
        ollama["next"] = httpx.Response(200, json={"response": "Yes."})
        client.portal.call(llm.generate_chat_response, "Is it signed?")
        for failure in (
            httpx.Response(500, text="down"),
            httpx.ReadTimeout("slow"),
        ):
            ollama["next"] = failure
            with pytest.raises(Exception, match="language model"):
                client.portal.call(llm.generate_chat_response, "Is it signed?")
        llm._runtime_degraded = False

        after = outcomes()
        assert {k: after[k] - before[k] for k in after} == {
            "success": 2,
            "error": 1,
            "timeout": 1,
        }
        assert (tokens("prompt") - prompt, tokens("completion") - completion) == (5, 2)
        assert _value(client, "roneira_llm_request_latency_seconds_count") == sum(
            after.values()
        )

    def test_provider_health_agrees_with_the_health_endpoint(self, client, ollama):
        llm = client.app.state.container.llm_service

        def reported():
            health = client.get("/api/health").json()["components"]["llm"]["status"]
            return health, _value(client, "roneira_provider_health", provider="ollama")

        assert reported() == ("ok", 1.0)
        llm._runtime_degraded = True
        llm._next_probe_at = float("inf")  # so that health does not ask again
        try:
            assert reported() == ("degraded", 0.0)
        finally:
            llm._runtime_degraded = False
            llm._next_probe_at = 0.0

    @pytest.mark.parametrize(
        ("method", "path", "endpoint", "status"),
        [
            ("GET", "/api/documents", "/api/documents", 200),
            (
                "GET",
                "/api/documents/no-such-id/status",
                "/api/documents/{document_id}/status",
                404,
            ),
            ("POST", "/api/auth/token", "/api/auth/token", 422),
            ("DELETE", "/api/health", "/api/health", 405),
            ("GET", "/api/health", "/api/health", 200),
            ("GET", "/no/such/page", "unmatched", 404),
        ],
    )
    def test_requests_are_labelled_with_the_full_route_template(
        self, client, auth_headers, method, path, endpoint, status
    ):
        labels = {"method": method, "endpoint": endpoint, "status": str(status)}
        before = _value(client, "roneira_http_requests_total", **labels)
        response = client.request(method, path, headers=auth_headers)
        assert response.status_code == status
        assert _value(client, "roneira_http_requests_total", **labels) == before + 1

    def test_a_rate_limited_request_keeps_its_route_template(self, client):
        """It is refused before the router has seen it."""
        app = FastAPI()
        app.include_router(api_router, prefix="/api")
        app.add_middleware(
            RateLimitMiddleware, requests_per_minute=1, expensive_per_minute=1
        )
        app.add_middleware(MetricsMiddleware)

        labels = {"endpoint": "/api/documents/{document_id}", "status": "429"}
        before = _value(client, "roneira_http_requests_total", **labels)
        limited = TestClient(app)
        assert limited.get("/api/documents/one").status_code == 503  # not started
        assert limited.get("/api/documents/two").status_code == 429
        assert _value(client, "roneira_http_requests_total", **labels) == before + 1

    def test_open_websockets_are_counted(self, client, auth_headers):
        def count():
            return _value(client, "roneira_active_connections", type="websocket")

        before = count()
        with client.websocket_connect(
            "/api/documents/ws/metrics", headers=auth_headers
        ) as socket:
            socket.receive_json()
            assert count() == before + 1
        assert count() == before

    @pytest.mark.asyncio
    async def test_embedding_cache_counts_hits_and_misses(self):
        from backend.observability.metrics import get_metrics
        from backend.services.embedding_service import EmbeddingService

        def counts():
            metrics = get_metrics()
            return [
                counter.labels(cache_type="embedding")._value.get()
                for counter in (metrics.cache_hits, metrics.cache_misses)
            ]

        service = EmbeddingService()
        hits, misses = counts()
        await service.embed_text("The renewal date")
        await service.embed_texts(["The renewal date", "The notice period"])
        assert counts() == [hits + 1, misses + 2]
