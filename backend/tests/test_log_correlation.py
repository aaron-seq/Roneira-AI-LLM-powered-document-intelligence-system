"""Every request can be found in the logs by its correlation ID."""

from __future__ import annotations

import io
import json
import logging

import pytest
from fastapi.testclient import TestClient

from backend.observability.structured_logging import (
    StructuredFormatter,
    TextFormatter,
    correlation_id_var,
    get_logger,
)


@pytest.fixture
def captured(request):
    """Attach a handler with the given formatter, as ``setup_telemetry`` does.

    Ask for it after the app: the first app of a test run replaces all handlers.
    """
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(request.param)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield stream
    root.setLevel(level)
    root.removeHandler(handler)


@pytest.fixture
def failing_client(workspace):
    from backend.main import create_application

    app = create_application()

    @app.get("/api/boom")
    async def boom():
        raise RuntimeError("the internal reason")

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("captured", [StructuredFormatter()], indirect=True)
def test_json_access_and_traceback_lines_carry_the_correlation_id(
    failing_client, captured
):
    failing_client.get("/api/boom", headers={"X-Correlation-ID": "find-me"})

    lines = [json.loads(line) for line in captured.getvalue().splitlines()]
    (access,) = [line for line in lines if line["logger"] == "backend.api.access"]
    assert access["correlation_id"] == "find-me"
    assert access["extra"]["http_status"] == 500
    assert access["extra"]["http_method"] == "GET"

    (error,) = [line for line in lines if "exception" in line]
    assert error["correlation_id"] == "find-me"
    assert "the internal reason" in error["exception"]["traceback"]


@pytest.mark.parametrize("captured", [TextFormatter("%(message)s")], indirect=True)
def test_text_access_and_traceback_lines_carry_the_correlation_id(
    failing_client, captured
):
    failing_client.get("/api/boom", headers={"X-Correlation-ID": "find-me"})

    lines = captured.getvalue().splitlines()
    (access,) = [line for line in lines if line.startswith("GET /api/boom -> 500")]
    assert access.endswith("[find-me]")
    (error,) = [line for line in lines if line.startswith("Unhandled exception")]
    assert error.endswith("[find-me]")


def _record(name: str = "backend.somewhere", **extra) -> logging.LogRecord:
    return logging.getLogger(name).makeRecord(
        name, logging.INFO, __file__, 1, "message", (), None, extra=extra
    )


class TestStructuredFormatter:
    def test_keeps_the_extra_fields_the_application_passes(self):
        entry = json.loads(StructuredFormatter().format(_record(duration_ms=1.5)))
        assert entry["extra"] == {"duration_ms": 1.5}

    def test_leaves_out_what_a_library_attaches(self):
        """Its content is not ours to vouch for: it may hold a header or a URL."""
        entry = json.loads(
            StructuredFormatter().format(_record("websockets.server", request="GET /"))
        )
        assert "extra" not in entry

    def test_a_correlation_id_on_the_record_wins_over_the_context(self):
        """A line written after the request ended still names its request."""
        token = correlation_id_var.set("context")
        try:
            formatter = StructuredFormatter()
            assert (
                json.loads(formatter.format(_record(correlation_id="record")))[
                    "correlation_id"
                ]
                == "record"
            )
            assert json.loads(formatter.format(_record()))["correlation_id"] == "context"
        finally:
            correlation_id_var.reset(token)


class TestTextFormatterShowsTheExtraFields:
    @staticmethod
    def _line(record: logging.LogRecord) -> str:
        return TextFormatter("%(message)s").format(record)

    @pytest.mark.parametrize("name", ["backend.a", "backend.b"])
    def test_a_field_follows_the_message(self, name, caplog):
        with caplog.at_level(logging.INFO, logger=name):
            get_logger(name).error("Processing failed", document_id="doc-1", tries=2)
        assert self._line(caplog.records[-1]) == (
            "Processing failed document_id=doc-1 tries=2"
        )

    def test_what_the_message_already_says_is_not_repeated(self):
        record = _record(http_status=200, duration_ms=12.34, details={})
        record.msg = "GET / -> 200 (12.3ms)"
        assert self._line(record) == "GET / -> 200 (12.3ms)"

    def test_the_values_of_a_statement_are_left_out(self):
        """They follow on their own lines, and include the text of documents."""
        error = (
            "(OperationalError) database is locked\n[SQL: INSERT]\n[parameters: secret]"
        )
        assert self._line(_record(error=error)) == (
            "message error=(OperationalError) database is locked"
        )
        assert len(self._line(_record(error="x" * 5000))) < 400

    def test_leaves_out_what_a_library_attaches(self):
        assert self._line(_record("websockets.server", request="GET /")) == "message"


def test_text_lines_outside_a_request_are_unchanged():
    assert TextFormatter("%(message)s").format(_record()) == "message"
