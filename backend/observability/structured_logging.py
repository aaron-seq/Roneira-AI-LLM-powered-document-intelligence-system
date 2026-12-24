"""
Structured Logging with Correlation IDs.

Provides JSON-structured logging with request correlation,
context propagation, and performance timing.
"""

import json
import logging
import time
import uuid
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Dict, Optional

# Context variables for correlation
correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="")
request_path_var: ContextVar[str] = ContextVar("request_path", default="")


#: What ``logging`` itself puts on a record. Anything else came from ``extra``.
_STANDARD_RECORD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "extra_fields",
}


def _record_correlation_id(record: logging.LogRecord) -> str:
    """Prefer the ID on the record: its line may be written after the request."""
    return getattr(record, "correlation_id", "") or correlation_id_var.get()


def _extra_fields(record: logging.LogRecord) -> Dict[str, Any]:
    """The fields that the application logged next to the message."""
    extra = dict(getattr(record, "extra_fields", {}))
    # Only the application's own fields. A library may attach a request, and
    # with it a header or a URL that holds a credential.
    if record.name.split(".")[0] == "backend":
        extra.update(
            (key, value)
            for key, value in vars(record).items()
            if key not in _STANDARD_RECORD_FIELDS and key != "correlation_id"
        )
    return extra


class TextFormatter(logging.Formatter):
    """Plain text: the message, its extra fields and the correlation ID."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        line = super().formatMessage(record)
        for name, value in _extra_fields(record).items():
            text = f"{value:.1f}" if isinstance(value, float) else str(value)
            # The first line only: a database error goes on with the values of
            # its statement, and they include the text of documents.
            text = text.strip().split("\n", 1)[0][:300]
            if value not in (None, "", {}, []) and text not in record.message:
                line += f" {name}={text}"
        correlation_id = _record_correlation_id(record)
        return f"{line} [{correlation_id}]" if correlation_id else line


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging.

    Outputs logs in JSON format with correlation IDs,
    timestamps, and context information.
    """

    def __init__(
        self,
        service_name: str = "roneira",
        include_caller: bool = True,
        include_exception: bool = True,
    ):
        """Initialize structured formatter.

        Args:
            service_name: Name of the service.
            include_caller: Include file/line info.
            include_exception: Include exception details.
        """
        super().__init__()
        self.service_name = service_name
        self.include_caller = include_caller
        self.include_exception = include_exception

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON.

        Args:
            record: Log record to format.

        Returns:
            JSON-formatted log string.
        """
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": self.service_name,
        }

        correlation_id = _record_correlation_id(record)
        if correlation_id:
            log_entry["correlation_id"] = correlation_id

        # Add request path if available
        request_path = request_path_var.get()
        if request_path:
            log_entry["request_path"] = request_path

        # Add caller information
        if self.include_caller:
            log_entry["caller"] = {
                "file": record.pathname,
                "line": record.lineno,
                "function": record.funcName,
            }

        # Add exception info
        if self.include_exception and record.exc_info:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]) if record.exc_info[1] else None,
                "traceback": self.formatException(record.exc_info),
            }

        extra = _extra_fields(record)
        if extra:
            log_entry["extra"] = extra

        return json.dumps(log_entry, default=str)


class ContextLogger:
    """Logger wrapper with context support.

    Provides structured logging with automatic context
    propagation and timing support.
    """

    def __init__(self, name: str, logger: Optional[logging.Logger] = None):
        """Initialize context logger.

        Args:
            name: Logger name.
            logger: Optional existing logger.
        """
        self._logger = logger or logging.getLogger(name)
        self.name = name

    def _log(
        self,
        level: int,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
        exc_info: bool = False,
    ) -> None:
        """Internal log method with extra fields.

        Args:
            level: Log level.
            message: Log message.
            extra: Optional extra fields.
            exc_info: Include exception info.
        """
        if extra:
            record_extra = {"extra_fields": extra}
        else:
            record_extra = {}

        self._logger.log(level, message, exc_info=exc_info, extra=record_extra)

    def debug(self, message: str, **kwargs) -> None:
        """Log debug message."""
        self._log(logging.DEBUG, message, kwargs if kwargs else None)

    def info(self, message: str, **kwargs) -> None:
        """Log info message."""
        self._log(logging.INFO, message, kwargs if kwargs else None)

    def warning(self, message: str, **kwargs) -> None:
        """Log warning message."""
        self._log(logging.WARNING, message, kwargs if kwargs else None)

    def error(self, message: str, exc_info: bool = False, **kwargs) -> None:
        """Log error message."""
        self._log(logging.ERROR, message, kwargs if kwargs else None, exc_info)

    def exception(self, message: str, **kwargs) -> None:
        """Log exception with traceback."""
        self._log(logging.ERROR, message, kwargs if kwargs else None, exc_info=True)

    def timed(self, operation: str) -> "TimedContext":
        """Create a timed context for logging operation duration.

        Args:
            operation: Operation name.

        Returns:
            TimedContext context manager.
        """
        return TimedContext(self, operation)


class TimedContext:
    """Context manager for timing operations."""

    def __init__(self, logger: ContextLogger, operation: str):
        """Initialize timed context.

        Args:
            logger: Logger to use.
            operation: Operation name.
        """
        self._logger = logger
        self._operation = operation
        self._start_time = 0.0

    def __enter__(self) -> "TimedContext":
        """Start timing."""
        self._start_time = time.perf_counter()
        self._logger.debug(f"Starting {self._operation}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """End timing and log duration."""
        duration_ms = (time.perf_counter() - self._start_time) * 1000

        if exc_type is not None:
            self._logger.error(
                f"Failed {self._operation}",
                duration_ms=round(duration_ms, 2),
                error=str(exc_val),
            )
        else:
            self._logger.info(
                f"Completed {self._operation}", duration_ms=round(duration_ms, 2)
            )


def get_correlation_id() -> str:
    """Get current correlation ID or generate new one.

    Returns:
        Correlation ID string.
    """
    correlation_id = correlation_id_var.get()
    if not correlation_id:
        correlation_id = str(uuid.uuid4())
        correlation_id_var.set(correlation_id)
    return correlation_id


def with_correlation_id(func: Callable) -> Callable:
    """Decorator to ensure correlation ID exists for function.

    Args:
        func: Function to wrap.

    Returns:
        Wrapped function.
    """

    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        get_correlation_id()  # Ensure ID exists
        return await func(*args, **kwargs)

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        get_correlation_id()  # Ensure ID exists
        return func(*args, **kwargs)

    import asyncio

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper


def get_logger(name: str) -> ContextLogger:
    """Get a context-aware logger.

    Args:
        name: Logger name.

    Returns:
        ContextLogger instance.
    """
    return ContextLogger(name)
