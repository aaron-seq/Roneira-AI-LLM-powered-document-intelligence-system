# Deployment

How to run Roneira for real use: one server process, its own disk, and a proxy with TLS in front.

## Pre-flight checklist

Set `ENVIRONMENT=production` first. Without it the server runs in development mode and checks nothing. With it, a
**required** item that is missing stops startup. The error names every problem at once and never shows a value.

- [ ] `ENVIRONMENT=production`
- [ ] **Required.** `DEBUG=false`
- [ ] **Required.** `SECRET_KEY`, at least 32 random characters:
      `python -c "import secrets; print(secrets.token_urlsafe(48))"`
- [ ] **Required.** `ALLOWED_ORIGINS`, the web app's address, and `ALLOWED_HOSTS`, the API's host names. Neither can be `*`
- [ ] **Required.** `DEMO_USER_PASSWORD` and `ADMIN_USER_PASSWORD`, at least 12 characters each. Both accounts exist
      in production too; see [Security](SECURITY.md#before-you-use-real-documents)
- [ ] **Required.** `REQUIRE_AUTHENTICATION` left at `true`
- [ ] TLS in front, and `FORWARDED_ALLOW_IPS` set to [the proxy's address](#behind-a-proxy)
- [ ] `REQUIRE_REAL_EMBEDDINGS=true`, so that a missing search model stops startup instead of leaving keyword search only
- [ ] The database and `UPLOAD_DIRECTORY` on storage that lasts and is [backed up](#backups)
- [ ] Traffic sent only while [`/api/health/ready`](#health-checks) answers 200
- [ ] The [retention command](#retention) on a schedule, and Prometheus reading `/api/metrics`

[.env.example](../.env.example) describes the other settings. The production Compose file passes on only the variables
it lists, so add any other one under `environment:`. Gunicorn does not read `.env`: outside Compose, set `PORT`,
`WORKER_TIMEOUT`, `GRACEFUL_TIMEOUT`, `KEEPALIVE`, `FORWARDED_ALLOW_IPS` and its `LOG_LEVEL` in the real environment.

## Docker

Put the required settings in `.env`, then:

```bash
docker compose -f docker-compose.production.yml up -d --build
```

This runs the API only, with SQLite on a volume. Set `DATABASE_URL` for PostgreSQL; the `postgres://` and `postgresql://`
addresses that hosting providers give out work as they are. The driver cannot do `channel_binding=require` and connects
without it. To check the server's certificate instead, use `sslmode=verify-full` and set `PGSSLROOTCERT` to the path of
its root certificate, in the environment of the process and not in `.env`. With Compose, add it under `environment:` and
mount the file.

For the web app, `Dockerfile.frontend` builds an nginx image that passes `/api` to a host named `api` on port 8000.

| Build argument | Effect |
|---|---|
| `BAKE_MODELS=true` | Puts the search models (about 180 MB) in the image. Without it, each new container downloads them before it is ready. The build needs `huggingface.co`. If you change `EMBEDDING_MODEL` or `RERANK_MODEL`, pass the same names here |
| `TORCH_INDEX_URL` | Selects the PyTorch build. The default is CPU only; the usual Linux package adds about 5 GB of NVIDIA libraries. For a GPU, use a CUDA address from [pytorch.org](https://pytorch.org/get-started/locally/) |

The image includes Tesseract and runs as a user without root rights.

## Behind a proxy

- **Client addresses.** `FORWARDED_ALLOW_IPS` names the proxies whose `X-Forwarded-*` headers are believed, each one in
  the chain. Until it is set, everyone behind the proxy shares one limit for sign-in. Use the proxy's own address, never
  `*` or a network that clients connect from.
- **Upload size.** Raise `client_max_body_size` in `deployment/nginx/frontend.conf` (64 MB) together with `MAX_FILE_SIZE`
  (50 MB).
- **Waiting time.** Allow 300 seconds for an answer, as the supplied nginx file and the web app do. An `OLLAMA_TIMEOUT`
  above that has no use.
- **Kept connections.** Set `KEEPALIVE` above the proxy's own idle timeout, or it can send a request on a connection that
  is closing.

## Health checks

| Endpoint | Use it for | Answer |
|---|---|---|
| `/api/health/live` | Deciding whether to restart the container | 200 while the process runs. It checks nothing else, so a database outage cannot cause a restart loop. With `REQUIRE_REAL_EMBEDDINGS=true` it answers only after the models are loaded: build them in with `BAKE_MODELS=true`, or allow time for the download |
| `/api/health/ready` | Deciding whether to send traffic | 503 while the database is unreachable or the search model is loading. It waits at most 5 seconds for the re-ranking model, which only improves the order |
| `/api/health` | Finding out what is wrong | Each part with its reason: `healthy`, `starting`, `degraded` or `unhealthy` |

If the search model cannot be loaded, the service becomes ready anyway, reports `degraded` and searches by keyword, unless
`REQUIRE_REAL_EMBEDDINGS=true`. `degraded` always means that something needs attention, although requests are answered.

The health and metrics paths ignore `ALLOWED_HOSTS`, so a probe can use the container's IP address.

## Ollama

Ollama writes the answers and summaries. Without it, search, comparison, export and extractive summaries still work.

Install it from [ollama.com](https://ollama.com/download), then get the default model. If it is missing, the app downloads it
in the background and `/api/health` says so:

```bash
ollama pull llama3.2:3b
```

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where it runs. Inside a container, `localhost` is the container; both Compose files use `host.docker.internal` instead |
| `OLLAMA_MODEL` | `llama3.2:3b` | The exact name that `ollama list` shows |
| `OLLAMA_TIMEOUT` | 120 | Seconds to wait for a reply |
| `OLLAMA_NUM_CTX` | 8192 | Tokens that a question, its passages, earlier messages and the answer may take together. A model with a smaller limit uses its own. `llama3.2:3b` takes 2.7 GB of memory with 2,048, 2.9 GB with 4,096 and 3.5 GB with 8,192 |

On Linux, Ollama listens only on its own machine's loopback address, which containers cannot reach. Start it with
`OLLAMA_HOST` set to the Docker bridge address. It has no sign-in, so do not open it to a network.

The app notices within half a minute when Ollama starts or stops, and `/api/health` gives the reason when it cannot be used.

## Scaling

**Run one process.** Conversations, upload progress and rate limits are kept in the memory of that process, and
documents are processed in it. Startup refuses `WORKERS` above 1. It cannot see `gunicorn -w` or `uvicorn --workers`, so
do not use those. PostgreSQL alone does not change this.

Documents are processed and models run inside that process, so a larger machine helps. `WORKER_TIMEOUT` (180 seconds)
replaces a process that has stopped responding; it does not limit slow answers, which `OLLAMA_TIMEOUT` does.

## Hosting platforms

`deployment/render.yaml` and `deployment/railway.toml` are untested starting points. Without a disk, each deploy loses
the uploaded files, and a SQLite database with them.

Serverless platforms do not fit: processing continues after the upload request ends, files need a disk that lasts, and
the search libraries are too large for most function limits.

## Monitoring

```bash
docker compose --profile observability up
```

This adds Prometheus (port 9090) and Grafana (port 3001, user `admin`, password from `GRAFANA_PASSWORD`) with a dashboard
to the development stack. The alert rules are in `deployment/prometheus/rules/alerts.yml`. Nothing sends them to you: add
an Alertmanager for that.

| Alert | Fires when |
|---|---|
| `RoneiraApiDown` | Metrics cannot be read for 2 minutes |
| `RoneiraHighErrorRate` | More than 5% of requests end in a server error |
| `RoneiraSlowRequests` | The slowest 5% of requests to an endpoint take over 10 seconds |
| `RoneiraEmbeddingsDegraded` | Search has been keyword-only for 10 minutes |
| `RoneiraRetrievalReturningNothing` | More than half of all searches find nothing |
| `RoneiraDocumentProcessingFailures` | More than two documents of a type fail within an hour, and they are most of that type |

Watch the two search alerts in particular: the service then still answers with status 200, but with worse results.

### Logs

The app logs to standard output, as JSON in production. Every line about a request has its `correlation_id`, which the
user finds in the `X-Correlation-ID` response header.

```bash
docker compose -f docker-compose.production.yml logs --tail 100 api
```

The Compose files set no log rotation. Set Docker's [`max-size` and `max-file`](https://docs.docker.com/engine/logging/drivers/json-file/)
before long use.

## Backups

Back up the database and `UPLOAD_DIRECTORY` together. The database holds the text, passages, search vectors and feedback;
the directory holds the original files. Conversations are not saved anywhere.

### Retention

Original files older than `SOURCE_RETENTION_DAYS` (30) are removed only when this runs. Schedule it, from the
directory of the service and with the same environment:

```bash
python -c "
import asyncio
from backend.core.database import DatabaseManager
from backend.repositories.document_repository import DocumentRepository
from backend.services.document_processor import DocumentProcessorService
from backend.services.retrieval_service import RetrievalService

async def main():
    database = DatabaseManager()
    await database.initialize()
    try:
        repository = DocumentRepository(database)
        processor = DocumentProcessorService(repository, RetrievalService(repository))
        removed = await processor.purge_expired_sources()
        print(f'removed {removed} expired source files')
    finally:
        await database.close()

asyncio.run(main())
"
```

It is safe while the service runs, because it uses only the database and the upload directory. A warning names every
file that it could not find or delete, and the next run tries those again. If it finds none of them, it runs in the wrong
directory or without the upload volume.

## Database migrations

The app applies pending migrations when it starts. To run them as a step of their own instead, set
`DB_AUTO_MIGRATE=false` and run this before the new version starts:

```bash
alembic upgrade head
```

Startup then refuses a database that is not at this version's latest migration, and says which one is missing. A process
still on the old version cannot restart after the migration, so finish the rollout.

```bash
alembic current               # the migration this database is at
alembic upgrade head --sql    # show the SQL without running it
alembic history --verbose     # list the migrations
```

> [!WARNING]
> `alembic downgrade` can delete data. Going below `0001_baseline` deletes every table. Back up first.

**A database from before migrations existed** has the tables but no `alembic_version`. With `DB_AUTO_MIGRATE=true` the app
recognises it and keeps the data. With `false`, run this once before the first upgrade:

```bash
alembic stamp 0001_baseline
```

### Search vectors: upgrading and going back

Search vectors are stored in the database, next to the text they belong to. The upgrade from the older index folder
(`VECTOR_STORE_PATH`) needs no command:

1. Back up the database, `UPLOAD_DIRECTORY` and the old folder.
2. Start the new version. It creates the vectors from the stored text in the background. Until that is done, a search can
   miss documents, and `/api/health` says how many are waiting.
3. The old folder is removed once its text is found in the database. If the texts differ, or the folder belongs to another
   database, it is kept and the log says why and what to do.

The same happens after you change `EMBEDDING_MODEL`, or when a model becomes available that was missing before.

Older versions left deleted text in unused parts of a SQLite file. The first start rewrites the file once (`VACUUM`),
which needs as much free disk space as the file is large.

Give a changed model a new name: the same name with other weights is not noticed.

To go back, restore the backup. Without one, run `alembic downgrade 0001_baseline` and start the older version. Its search
finds a document only after you index it again: send `{"content": "…"}` to `POST /api/documents/{id}/index`, with the text
that `GET /api/documents/{id}` returns as `result.original_text`.

**Limits.** Search compares the question with every passage of the user, so nothing is missed. It was tested with up to
100,000 passages for one user. Each takes about 1.5 KB of memory, or 2.4 KB without a search model, and up to 512 MB stay in
memory.
