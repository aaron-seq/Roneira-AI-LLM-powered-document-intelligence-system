# Architecture

How Roneira is built, what happens to a document and a question, and why the less obvious choices were made.

## Overview

```text
backend/
├── main.py            Creates the app: middleware order, startup and shutdown
├── api/
│   ├── dependencies.py  Builds every service once
│   ├── security.py      Sign-in checks
│   ├── middleware.py    Correlation IDs, headers, limits, metrics
│   └── routers/         Documents, chat and search, sign-in, health
├── services/          The work: extraction, search, chat, comparison, export
├── repositories/      The only code that reads and writes the database
├── core/              Settings, database engine, tables
├── models/            Request and response formats
└── observability/     Logs and metrics
src/                   React web app
research/              Separate evaluation and test-data tools; the app does not import them
```

Dependencies point one way: routers → services → repositories → database.

`api/dependencies.py` builds the services at startup and keeps them on `app.state`, so two apps in one process, as in the
tests, share nothing. **Uploads and chat must get the same `RetrievalService`.** With one each, an upload would be indexed
where chat does not look, and every answer would come back without sources.
`TestRetrievalSeesUploadedDocuments` guards this.

## Startup

1. The database is opened and migrated, then the services are built. Nothing here loads a model.
2. The server accepts connections. `/api/health/live` answers.
3. The search models load in a background task. Until they are ready, `/api/health/ready` answers 503 and searches wait.

The task starts last, because Python code that loads a model blocks everything else that is still starting.

Searches wait instead of using keywords meanwhile, because keyword vectors and model vectors cannot be compared. Mixing
them would give wrong results with normal-looking scores.

`REQUIRE_REAL_EMBEDDINGS=true` loads the models before step 2, so that a missing model stops startup.

## What happens to a document

```text
POST /api/documents/upload
  ├─ no valid token ─────────────► 401, body not read
  ├─ too large ──────────────────► 413, as soon as the limit is passed
  ├─ type not accepted, or content that does not match it ► 400
  └─ 202 with a document_id, status "queued"

in the background, status "processing"
  ├─ 10 %  extract the text, with OCR for scanned pages ► "failed" with a reason
  ├─ 40 %  names, dates, amounts, personal-data counts, summary
  ├─ 75 %  split into passages, index them ► "failed" with a reason
  └─ 100 % "completed"
```

- Progress is written to the database, so it survives a page refresh. The web app asks for it repeatedly; other
  clients can use the [WebSocket](SECURITY.md#sign-in-and-ownership).
- The PDF text carries `--- Page N ---` markers, and it is split at them before anything else. Each passage therefore
  belongs to exactly one page, which is what makes a citation checkable.
- The language model only adds to a result. Without it the summary is made of sentences from the text, and
  `summary_source` says which kind it is.
- `POST /api/documents/{id}/index` indexes a document again. A body of `{}` uses the stored text; `content` replaces the
  text, the summary and the personal-data counts too. It answers 409 while the document is being processed.
- A document deleted during processing stays deleted. One interrupted by a restart is marked failed at the next start.

## Search

### Ranking

1. The question becomes a vector and is compared with the user's passages. Four times as many as requested are kept.
2. Passages below `RETRIEVAL_MIN_SCORE` are dropped.
3. A keyword score (BM25) is added, because vectors find similar meaning but can rank a passage about invoices above
   the one that contains `INV-2025-1001`.
4. A cross-encoder reads the question together with each passage and sets the final order. It is too slow for a whole
   library, but not for a short list.

The reported `score` is always the vector similarity. The cross-encoder's numbers are not similarities, so storing them
there would break the threshold and the displayed match.

Steps 3 and 4 only reorder. A passage that step 1 leaves out does not come back.

**Without the models**, vectors are made from hashed words and step 4 is skipped. Their scores do not separate a match from
noise, so instead of the threshold in step 2 a passage must share a meaningful word with the question. Every passage that has
one is considered, and those with the rarest words are kept first.

`/api/search` uses the `min_score` of the request, 0 by default, and so returns the nearest passages even when nothing
fits.

### Measured

`scripts/eval_retrieval.py --compare` asks 13 reworded questions about the 22 sample documents and checks which document
comes first.

| Ranking | With the models: first, in top 3, MRR | Without: first, in top 3, MRR |
|---|---|---|
| Vectors only | 62%, 77%, 0.699 | 31%, 54%, 0.410 |
| Vectors and keywords | 69%, 100%, 0.821 | 69%, 92%, 0.801 |
| All steps | 69%, 92%, 0.814 | Not available |

Measured on 2026-12-24. CI prints the figures with the models for every pull request. The set is small and written by the
project itself, so use it to compare two versions, not to predict results on your documents.

Keywords help most. On this set the cross-encoder does not: it moves one answer out of the top 3, and it costs time and
memory on every question. That is one question of 13, too few to decide on, so it stays on by default. Compare on your
own documents: `RERANK_RESULTS=false` switches it off, and `HYBRID_RETRIEVAL=false` switches off the keywords.

**Completeness.** Older versions used an approximate index (ChromaDB 1.5.9 with its default settings). It can leave out the
passage that fits best, and nothing shows it. Search now compares every passage. Both were given the same vectors from the
default model and asked for 20 results, except in the last row, which was measured through the API with 1, 5 and 20:

| Library | Searches | Best passage missed before | Now |
|---|---|---|---|
| Sample documents and this documentation, 179 passages | 300 | 0 | 0 |
| READMEs and licences of npm packages, 1,000 passages | 600 | 0 | 0 |
| The same, 3,000 passages | 600 | 17 (2.8%) | 0 |
| A made-up manual of 1,500 equal passages and one short note | 15 | 15 | 0 |

**Time.** With 100,000 passages of one user in 500 documents a search took 0.05 to 0.07 seconds, and the first one after a start 1
second. Without a model the first one took 31 seconds, because the vectors are then made from the text. Other requests were
answered meanwhile. Measured on 2026-12-24 on four shared processor cores, without the re-ranking step.

### Where vectors are stored

Each document has one row in `document_vectors` with the vectors of all its passages, the name of the model and a
version. Passages and vectors are written in one transaction and deleted with the document, so they cannot disagree.

A search compares the question with every passage it may use, so it cannot miss one. Vectors stay in memory between
searches, up to 512 MB. The version is checked on every search, so a replaced or deleted document is never answered from
memory.

Keyword vectors are not stored but made from the text when needed. When a model becomes available, or a different one is
configured, a background task creates the missing vectors. What fails is tried again after a minute, then less and less
often. Until then the documents concerned are missing from searches, and every answer counts them in `documents_waiting`.

## Answering a question

```text
POST /api/chat
  ├─ refuse an empty, very long or clearly manipulative message
  ├─ find the user's documents          ◄ nobody else's text can enter an answer
  ├─ refuse with 409 if the question names a document that is unfinished or failed
  ├─ search, keep the passages that fit in 4,000 characters and in the model's context window
  ├─ add the latest earlier messages that still fit, up to 2,000 tokens
  ├─ ask the model, each passage labelled [Source N: file, page]
  └─ answer, sources, grounded, documents_waiting, embeddings_are_real, answer_truncated
```

| Field | Meaning |
|---|---|
| `sources` | Only passages that the model was given |
| `grounded` | The answer was written from those passages. `false` when nothing matched, when the model failed, or when search was switched off |
| `documents_waiting` | How many of the user's documents were not searched, because they are still being processed or have no vectors yet |
| `answer_truncated` | The answer stopped at the length limit |

When nothing matches, the answer also begins with a sentence that says so. When the model fails, the passages are still
returned. One question per conversation is answered at a time, so a late answer cannot land in the next turn.

**Context window.** A model reads a limited number of tokens, `OLLAMA_NUM_CTX`. If a prompt is longer, Ollama by default drops
its beginning, where the passages are, and answers anyway. So the app fits the prompt itself, passages first, and tells
Ollama to refuse what is still too long. Ollama cannot count tokens in advance. `token_estimate.py` estimates them, rather too
many than too few.

## Comparing two documents

`GET /api/documents/compare` compares the stored text paragraph by paragraph and quotes both sides with their pages. Lines
would show every reflowed line as changed, and single words lose their context. Only text that marks no paragraphs, such as
a CSV file, is compared line by line. No model is involved, so it cannot report a change that is not in the text. Pages that could not be read are listed, because a change there would go unnoticed.

## Data model

| Table | Holds |
|---|---|
| `documents` | Status, owner, text, summary, SHA-256 of the upload, location of the original |
| `document_chunks` | Passages with page and position; deleted with the document |
| `document_vectors` | [Search vectors](#where-vectors-are-stored); deleted with the document |
| `chat_feedback` | One row for each rating of an answer |

**Ownership** is checked in `DocumentRepository`. `owner_id` is a required argument, and code that serves no user passes
`ANY_OWNER`, so an endpoint cannot leave it out by accident.

**Schema changes** go through Alembic; see [migrations/README.md](../migrations/README.md). Startup handles these cases:

- A database with every table but no `alembic_version` was made before migrations existed. It is marked as being at the
  baseline, and its data stays.
- One with only some of the tables is refused. Neither creating the missing ones nor deleting the others is safe without
  a person looking.
- After a failed migration the app starts only if the database reached the latest version anyway, because another process
  migrated it at the same time.

## When something fails

The rule is to keep working where possible, and to say so.

| What fails | What happens | Where it shows |
|---|---|---|
| Search model | Keyword search only | `/api/health`, `embeddings_are_real`, `roneira_embedding_backend_real` |
| Re-ranking model | Steps 1 to 3 decide the order | `/api/health` |
| Creating search vectors | The other documents are searched, and it is tried again | `/api/health`, `documents_waiting` |
| Ollama | Search and sources, but no written answer | `/api/health` with the reason, `grounded: false` |
| A prompt that is too long | No written answer. The message asks for a new conversation or a shorter question | The answer, `grounded: false` |
| Tesseract | Scans and images are refused, other files work | The document's error and `ocr_unavailable_reason` |
| A page of a scan | The rest is used | `ocr_skipped_pages`, the web app, the export and the comparison |
| Extraction or indexing | The document is `failed` with a reason | Its status, `roneira_documents_processed_total{status="error"}` |
| Database | Requests fail | `/api/health/ready` answers 503, `/api/health/live` still 200 |

## Middleware order

From the outside in:

1. **Correlation ID**, so every later log line has it.
2. **Security headers**, so error responses get them too.
3. **Metrics**, labelled by route pattern. Document IDs in labels would create endless series.
4. **CORS**, outside everything that can refuse a request, so a browser can read the refusal.
5. **Unhandled errors**, inside the four above, so a 500 has their headers.
6. **Allowed hosts**, only when `ALLOWED_HOSTS` names some. Health and metrics paths are exempt.
7. **Rate limit**.
8. **Body size**, and the token check for uploads.

## Configuration

`backend/core/config.py` holds every setting that the application reads, and `.env.example` describes them. Three groups
live elsewhere: [Gunicorn's settings](DEPLOYMENT.md#pre-flight-checklist), the ports and passwords in the Compose files, and
the web app's `VITE_API_URL` (address of the API, set at build time) and `VITE_API_BASE_URL` (where `npm run dev` sends API
requests).

pydantic-settings ignores `Field(env="...")`. A variable whose name differs from its field needs `validation_alias`.

## Unwired modules

`backend/training/` (exports data and settings for training) and `backend/observability/tracing.py` (OpenTelemetry) are not
used by the running app, and coverage leaves them out. Whoever connects one adds tests and removes it from `.coveragerc`.

## Dependencies

Every direct dependency must be used by the app, a script or a test. PyTorch comes with sentence-transformers and is by far
the largest; the [Docker image](DEPLOYMENT.md#docker) uses its CPU build. asyncpg is for PostgreSQL, and Alembic for
migrations. mypy checks against the Python version it runs on, so its result matches CI only on the same version.
