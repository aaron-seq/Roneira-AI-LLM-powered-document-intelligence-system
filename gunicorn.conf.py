"""
Gunicorn configuration for the production image.

Every variable here is read from the process environment, never from ``.env``.
The Uvicorn worker does its own networking and takes only some of Gunicorn's
settings: ``worker_connections`` and the ``limit_request_*`` family do nothing
with it.

https://docs.gunicorn.org/en/stable/settings.html
"""

import os

# --- Server Socket ---
# The address and port to bind the server to.
# Using '0.0.0.0' makes the server accessible from outside the container.
bind = f"0.0.0.0:{os.getenv('PORT', '8000')}"

# --- Worker Processes ---
# On-disk ChromaDB (PersistentClient) and in-process MemoryService / rate limits
# are single-process only; multiple workers writing the same Chroma directory
# corrupt the index and split conversation memory across processes. Keep
# workers=1 unconditionally and fail fast if an operator sets WORKERS > 1.
workers = int(os.getenv("WORKERS", "1"))
if workers > 1:
    raise RuntimeError(
        f"WORKERS={workers} is not supported: this deployment uses on-disk "
        "Chroma PersistentClient and in-process MemoryService, which are "
        "single-process only. Set WORKERS=1."
    )

# FastAPI is an ASGI application, so the worker has to be an ASGI one.
worker_class = "uvicorn.workers.UvicornWorker"

# No max_requests: with one worker, recycling it drops every conversation and
# interrupts whatever document is being processed.

# Seconds the event loop may stand still before Gunicorn replaces the worker.
# This does not limit a request: one that waits for the model leaves the loop
# free, and OLLAMA_TIMEOUT limits that wait.
timeout = int(os.getenv('WORKER_TIMEOUT', '180'))
# Seconds a stopping worker may take to finish its requests.
graceful_timeout = int(os.getenv('GRACEFUL_TIMEOUT', '30'))
# Seconds an idle connection stays open. Behind a load balancer that reuses
# connections, set this above the balancer's own idle timeout, or it can send a
# request on a connection that the worker is closing.
keepalive = int(os.getenv('KEEPALIVE', '5'))

# --- Logging ---
# No access log: the application writes that line, with the correlation ID.
errorlog = "-"
loglevel = os.getenv('LOG_LEVEL', 'info').lower()

# The application logs JSON in production. The worker hands Gunicorn's handlers
# to Uvicorn, so this makes the lines of both servers JSON as well.
if os.getenv("ENVIRONMENT") == "production":
    logconfig_dict = {
        "formatters": {
            "json": {"()": "backend.observability.structured_logging.StructuredFormatter"}
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "stream": "ext://sys.stdout",
            }
        },
        "root": {"level": loglevel.upper(), "handlers": ["console"]},
        "loggers": {
            "gunicorn.error": {
                "level": loglevel.upper(),
                "handlers": ["console"],
                "propagate": False,
            }
        },
    }

# --- Server Hooks ---
# These functions are called at different points in the server's lifecycle.
# They are useful for logging and other setup/teardown tasks.

def on_starting(server):
    """Called just before the master process is initialized."""
    server.log.info("Gunicorn master process is starting.")

def when_ready(server):
    """Called just after the server is started."""
    server.log.info(f"Server is ready. Spawning {server.cfg.workers} workers.")

def on_exit(server):
    """Called just before Gunicorn exits."""
    server.log.info("Gunicorn is shutting down.")
