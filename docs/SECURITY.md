# Security

What Roneira protects against, what it does not, and what to change before you put real documents in it.

## Before you use real documents

Roneira has two built-in accounts, `demo` and `admin`, defined in `backend/services/auth_service.py`. Their
development passwords are public. There is no registration, password reset or user management.

1. Set `ENVIRONMENT=production`. The server then refuses to start with unsafe settings, the public passwords
   included. The [pre-flight checklist](DEPLOYMENT.md#pre-flight-checklist) lists them.
2. Keep `SECRET_KEY` secret. Anyone who has it can create a valid token for any user.
3. Put TLS in front. Over plain HTTP, anyone on the network path can read tokens and documents.
4. For anyone beyond people you already trust, replace `AuthService._build_default_users` with a real user store.

## What is enforced

### Sign-in and ownership

- Every endpoint needs a valid bearer token except `/api/`, `/api/auth/token` and its alias `/api/auth/login`,
  `/api/health`, `/api/health/live`, `/api/health/ready`, `/api/metrics` and `/api/documents/formats/supported`.
  Outside production, the API reference (`/api/docs`, `/api/redoc`, `/api/openapi.json`) is public too.
- Health and metrics show component states, error reasons and counters, but no document content. Block them at your
  proxy if the internet should not see them.
- Tokens are signed with one fixed algorithm, so a token that names another one, or `none`, is refused.
- The database layer filters by owner, so a new endpoint cannot forget to. Work that serves no user has to say so.
- Someone else's document answers 404, not 403, because a 403 would confirm that it exists.
- A failed sign-in gives the same message and takes about the same time whether or not the user exists.
- Passwords are stored as PBKDF2-SHA256 hashes.
- Conversations belong to the signed-in user, so knowing another person's session id reveals nothing.

**WebSocket** (`/api/documents/ws/{client_id}`): sign in with an `Authorization: Bearer` header, or send
`{"type": "auth", "token": "..."}` within 10 seconds. A browser's `Origin` must be in `ALLOWED_ORIGINS`, and a client
can follow only its own user's documents. `client_id` has no effect. The connection closes when the token expires, and
one address can have 50 open.

### Uploads

Checks run in this order:

1. The token, before the body is read.
2. The size. Above `MAX_FILE_SIZE` the upload stops with 413. Every other request is limited to 10 MB.
3. The name, which may not hold control characters, and the extension, against the accepted list.
4. The content, which must match the extension. Empty files are refused.
5. What it takes to read. A file, except text up to 1 MB, is read in a process of its own, which gets 10 minutes and
   1.5 GB of memory. A `.docx`, which is a zip file, may have at most 10,000 entries and 100 MB unpacked, an image at most 90
   megapixels, and any uploaded document at most 5,000,000 characters of text. Otherwise it fails with that reason.

Two to four files are read at the same time, depending on the number of processors, and no user can take the last place.
The memory limit needs Linux, which includes the Docker image. On macOS and Windows there is none, so use those for
development only.

Files are stored under a generated name, never the uploaded one. Originals are sent back as attachments to their owner
only, so a browser never opens an uploaded file as a page of this site.

### Rate limits

`RATE_LIMIT_PER_MINUTE` covers all requests except health and metrics. Uploads, indexing, chat, search and comparisons
have their own, lower limit in `RATE_LIMIT_EXPENSIVE_PER_MINUTE`. A user's comparisons run one after the other, and
each is given up after about 10 seconds.

Clients are told apart by the user in a valid token, otherwise by network address. Sign-in always counts per address.
Behind a proxy, set `FORWARDED_ALLOW_IPS` to the proxy's own address. Never use `*` or a network that clients connect
from, because a client could then choose the address it is counted under.

### Headers and errors

- Every API response carries `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`,
  `Cross-Origin-Opener-Policy` and a `Content-Security-Policy` that allows nothing. The API reference pages have a
  looser policy, because they load scripts from a CDN.
- `Strict-Transport-Security` is sent only in production.
- The nginx image that serves the web app sends its own policy: scripts from its own address only.
- An unexpected error returns a general message and a correlation ID. The details go only to the logs.

### Exports

Text from a document is escaped in a Markdown export, so that opening one shows the text and loads nothing.

## What is not defended against

| Gap | What it means | What you can do |
|---|---|---|
| **Prompt injection** | Text in a document can try to steer the model. Passages are labelled as sources, which helps but guarantees nothing | Treat answers as untrusted. Do not connect them to actions |
| **No encryption at rest** | Originals and text are stored as plain files and database rows | Use an encrypted disk. Set `RETAIN_SOURCE_FILES=false` to delete originals after processing |
| **No audit log** | Nothing records who read which document | Keep the access logs. They have paths and correlation IDs, but no user names |
| **Personal data is not removed** | The app counts possible personal data and shows types and counts. The text is stored and searchable as it is | Do not upload what must not be stored |
| **The reading process is not a sandbox** | Its limits are against overload. It runs as the same system user as the server, so a flaw in a PDF, Word or image library could reach the stored documents, the settings and `SECRET_KEY` | Install updates of `requirements.txt`. A container of its own protects the rest of the machine, not the documents |
| **No malware scan** | An uploaded file can be downloaded again | Scan `UPLOAD_DIRECTORY` if you do not trust everyone who uploads |
| **Tokens cannot be revoked** | A token works until it expires, 30 minutes by default | Keep `ACCESS_TOKEN_EXPIRE_MINUTES` low. Changing `SECRET_KEY` ends every session |

## Data handling

- **Stored:** the original file, the extracted text, passages with page numbers, search vectors, summaries, counts of
  possible personal data, answer feedback and the SHA-256 of the upload.
- **Where:** the database and `UPLOAD_DIRECTORY`.
- **Sent elsewhere:** document text and questions go to `OLLAMA_BASE_URL`, which is this machine unless you change it.
  Model weights are downloaded from Hugging Face. The app itself sends no usage data.
- **Kept for how long:** originals are removed only when you run the [retention command](DEPLOYMENT.md#retention).
  Everything else stays until you delete the document.

### Deletion

Deleting a document removes its record, text, passages, vectors, original file and the conversation in its viewer.
If a step fails, the document stays and the error says so. If the original is no longer where it was stored, the document
is deleted and the log names the missing file.

- **SQLite** overwrites deleted text in the database file. If you switch the database to WAL mode, deleted text can stay in
  the `-wal` file until SQLite empties it, at the latest when the server stops.
- **An old search index:** older versions kept a ChromaDB folder (`VECTOR_STORE_PATH`), which can also hold text of
  deleted documents. It is removed at the first start of this version. If it is kept, the log says why at every start:
  delete the folder yourself once you do not need it.
- **PostgreSQL** keeps deleted rows in its files until `VACUUM FULL` runs, and in its write-ahead log until that is
  recycled.
- Backups and logs are not touched. The log can quote a file that could not be read. A chat in another page can still
  quote the document until it is cleared or the server restarts.

## Running the security checks

```bash
pip install bandit pip-audit
bandit -r backend/ -ll -x backend/tests
pip-audit --requirement requirements.txt --strict
```

CI runs both on every pull request, and a finding fails the build. `.github/workflows/ci.yml` lists the accepted
advisories with the reason for each, so a local run can show more.

## Reporting a vulnerability

Please **do not** open a public issue, and keep the details out of pull requests.

This repository has no private reporting channel yet. [Issue #56](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/56)
tracks that. Until there is one, use a private contact method you already have, or open an issue that says only that
you want to report a security problem.
