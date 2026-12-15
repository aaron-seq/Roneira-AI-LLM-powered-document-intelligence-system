"""
Gunicorn Configuration for the LLM Document Intelligence System

This file provides a centralized configuration for the Gunicorn production server.
It is optimized for performance and reliability in a containerized environment.

For more information on Gunicorn settings, see the official documentation:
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

# The type of worker to use. 'uvicorn.workers.UvicornWorker' is ideal for
# running ASGI applications like FastAPI.
worker_class = "uvicorn.workers.UvicornWorker"

# The maximum number of simultaneous connections a worker can handle.
worker_connections = 1000

# The maximum number of requests a worker will process before restarting.
# This helps prevent memory leaks.
max_requests = 1000
max_requests_jitter = 50  # Adds randomness to the restart timing.

# Document processing and LLM inference run inside the worker. Gunicorn's
# 30s default would kill a worker mid-inference on a slow model, so the
# timeout is raised and made configurable.
timeout = int(os.getenv('WORKER_TIMEOUT', '180'))
graceful_timeout = int(os.getenv('GRACEFUL_TIMEOUT', '30'))
# Keep-alive slightly above a typical load balancer idle timeout so the
# balancer, not the worker, closes idle connections.
keepalive = int(os.getenv('KEEPALIVE', '5'))

# --- Logging ---
# Redirect access and error logs to stdout and stderr, which is standard
# for containerized applications.
accesslog = "-"
errorlog = "-"
loglevel = os.getenv('LOG_LEVEL', 'info').lower()

# --- Process Naming ---
# A descriptive name for the Gunicorn process.
proc_name = 'llm-doc-intelligence-server'

# --- Security ---
# Limits on request line and header sizes to mitigate certain types of attacks.
limit_request_line = 8190
limit_request_fields = 100
limit_request_field_size = 8190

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
