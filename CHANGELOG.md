# Changelog

Changes that people who use or run Roneira will notice. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). There is no tagged release yet.

## [Unreleased]

### Before you upgrade

1. Back up the database, the upload folder and the old index folder (`VECTOR_STORE_PATH`).
2. In production, set `DEMO_USER_PASSWORD` and `ADMIN_USER_PASSWORD` (at least 12 characters each), `ALLOWED_ORIGINS` and
   `ALLOWED_HOSTS`. The server does not start without them. `docker-compose.production.yml` needs them too ([#58], [#60]).
3. Remove `WORKERS`, or set it to 1. Anything higher stops the server, on PostgreSQL too ([#72]).
4. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to its address. Otherwise all clients share one sign-in limit.
5. With `DB_AUTO_MIGRATE=false`, run `alembic upgrade head` first. The server no longer starts on a database that has a
   migration to apply ([#91]). A database from before migrations existed needs `alembic stamp 0001_baseline` before that.
6. Expect a while of incomplete search after the first start. The search vectors move into the database, and
   [Deployment](docs/DEPLOYMENT.md#search-vectors-upgrading-and-going-back) explains the move and the way back. If you run
   the [retention command](docs/DEPLOYMENT.md#retention) on a schedule, copy the new version of it.
7. Change any client of the document WebSocket: it has to [sign in](docs/SECURITY.md#sign-in-and-ownership) ([#75]).

### Added

- Dashboard: load more documents, filter them by status or name, and delete them from the list or the viewer ([#85]).
- Upload: shows the accepted types, the size limit and whether OCR works. Failed files can be sent again, also when the
  processing failed ([#62], [#86]).
- Pages that could not be read are named, and unreadable characters are counted, on the upload page, in the viewer, in
  exports and in comparisons ([#76], [#85]).
- An answer that was cut off at the length limit says so (`answer_truncated` in the API).
- A Docker image can include the search models (`BAKE_MODELS=true`), and `TORCH_INDEX_URL` selects the PyTorch build ([#49]).
- Alert rules are loaded by the monitoring stack, and Ollama calls are measured ([#88]).
- `DB_ECHO` logs SQL statements ([#51]).
- `OLLAMA_NUM_CTX` sets how much text the language model reads at once. A missing model is downloaded in the background.
- `/api/health` reports re-ranking and OCR. Chat and search answers say how many documents were not searched yet
  (`documents_waiting` in the API), and the dashboard says why capabilities are reduced ([#96]).
- A dev container, `make` shortcuts, issue forms, a code of conduct and a [documentation index](docs/README.md).

### Changed

- Search compares the question with every passage, and its vectors are stored in the database. ChromaDB is gone
  ([#46], [#97], [#99]).
- The Docker image uses the CPU build of PyTorch, which leaves out about 5 GB of GPU libraries ([#49]).
- SQLAlchemy 2.1, asyncpg 0.32, FastAPI 0.168 and newer versions of 14 other packages. Without Docker, run
  `pip install -r requirements.txt` and `npm ci` again.
- `docker compose up`, `npm run dev` and `python -m backend.main` open their ports on this machine only.
  `BIND_ADDRESS=0.0.0.0`, `npm run dev -- --host` and `HOST=0.0.0.0` open them to the network ([#87]).
- `POST /api/documents/{id}/index` applies `chunk_size` and `chunk_overlap` and uses the server's values without them. New
  `content` also replaces the stored text and summary. While the document is being processed the answer is 409 ([#78]).
- PDF, Word and image files are read in a separate process with [limits](docs/TROUBLESHOOTING.md#reading-files) on time,
  memory (Linux) and text, two to four files at a time. The others show as queued ([#76]).
- A question about a document of yours that is not ready, or that failed, gets 409.
- Request bodies other than uploads are limited to 10 MB. Search queries are limited to 10,000 characters.
- Comparisons and `POST /api/documents/{id}/index` count towards `RATE_LIMIT_EXPENSIVE_PER_MINUTE`. A user can
  run one comparison at a time, and one that takes longer than about 10 seconds is refused.
- In `POST /api/documents/{id}/index`, `chunk_overlap` may be at most half of `chunk_size`, and `content` may have at most
  5,000,000 characters, `metadata` 10,000. Lists and objects in a JSON body may be nested about 20 levels deep.
- The document WebSocket closes when the token expires, and one address can have 50 connections.
- Names of uploaded files may not hold control characters.
- Regenerating an earlier answer removes the later turns, after asking ([#63]).
- Production logs are JSON on every line, and each line about a request has its correlation ID.
- The Markdown export says that personal data is not removed from it ([#95]).

### Removed

- The upload fields `extract_tables` and `extract_images` and the chat field `stream`. None of them did anything, and a
  request that still sends them works ([#87]).
- `pii_detection_enabled` and `auto_mask_pii` in the answer of `GET /api/rag/stats`. Questions were never masked.
- `PROCESSED_FILES_DIRECTORY`. Nothing was ever written to that folder.
- Three demo scripts in `scripts/` that did not use the research tools, and the unused agent orchestrator ([#89]).

### Fixed

- Start-up: comma-separated settings, `postgres://` addresses, the container health check, and the owner of the data folder
  ([#58], [#59], [#60], [#72]).
- `docker compose up` works on Linux when your user ID is not 1000 ([#72]).
- The web container calls the API through its own address instead of `localhost:8000` ([#70]).
- Refused requests and server errors carry the same headers as other responses ([#71]).
- Search: other users' documents no longer push yours out of the results, a search in chosen documents finds them, and
  keyword search matches on shared words ([#64], [#96]).
- Your question is searched as you typed it ([#82]).
- A document deleted during processing leaves nothing behind, and a delete that fails says so and can be repeated ([#65]).
- Documents that a restart interrupted are marked failed ([#95]).
- Page numbers in citations, and the overlap between passages ([#74]).
- Text files that are not UTF-8 or that hold JSON or code, very large images, and oversized Word files ([#76]).
- Text that was left out without a word: later pages of a TIFF, scans under a stamp, and text boxes, nested tables,
  headers, footers and notes in Word files. A PDF without any text fails instead of finishing empty ([#74]).
- One user's scans no longer hold up everyone else, and the server stops within seconds during a scan.
- Comparison keeps pages apart, counts every change and no longer leaves out short paragraphs ([#80]). PDF and Word files
  are compared paragraph by paragraph. Before, one edit marked the whole page or file as changed. Upload a document again
  to get its paragraphs.
- Summaries by the language model no longer fail when a small model leaves its JSON incomplete ([#77]).
- Exports work for every filename, and show text from a document as text instead of as formatting, links or pictures.
- A document is no longer left "processing" when the database was locked or away for a while as it failed.
- The [retention command](docs/DEPLOYMENT.md#retention) keeps on record the files that it could not find, and names them.
- Keyword search ignores filler words such as "what" and "the", so a question about an invoice number finds that invoice.
- The production Compose file passes on every documented setting. It silently dropped 16 of them.
- The details of a document show amounts such as "$1.2M" whole (it said "$1"), dates such as "1 February 2027", and phone
  numbers and links as they are written.
- Without a network, search models that are already on the machine load in seconds, and without them the server is ready in
  about half a minute. Both took minutes ([#49]).
- Without a search model, every passage that has a word of the question is considered ([#96]). Words with accents and in
  other alphabets count too.
- `DATABASE_URL` options that the driver cannot use, such as `application_name`, are named in the startup error.
- Chat: the settings reach the model, a late answer cannot land in another chat, and an answer is never marked as based on
  your documents when the model failed ([#61], [#63], [#77]).
- "Detailed" chat answers use eight passages, as the button says. Mostly five or six fitted ([#61]).
- In a long conversation the passages from your documents keep their place in what the model reads.
- Chat stays on screen when you visit another page, and an answer that was written meanwhile is there when you return
  ([#87]).
- `/api/health` notices when Ollama starts or stops, and says why it cannot be used ([#77]).
- Uploads have no time limit in the browser and go on when you open another page. A brief outage no longer signs you out,
  signing out counts for every tab, and errors show the server's reason ([#83], [#87]).
- The web app works over plain HTTP on a local network ([#90]).
- Document lists load without reading every document's text ([#81]).
- With SQLite, a write waits up to 30 seconds for others. With many users at once, a delete could fail after 5.
- Values that are not valid JSON, such as `NaN`, are refused with 422, and NUL characters are taken out of texts. With
  PostgreSQL both ended in a server error ([#78]).
- The upload page and the chat say in plain words why a file or a question is refused.
- Long file names wrap, and with reduced motion switched on, Escape closes the menu on a phone and nothing goes on moving
  ([#84]).
- The chat message box stays within reach on small phones, and text contrast meets WCAG AA ([#84]).
- After you sign out, no message on screen names your files.
- Every dashboard panel shows recorded data ([#88]).
- The research tools: nDCG stays at or below 1 (thanks to [feiiiiii5](https://github.com/feiiiiii5)), and generated data sets
  and the ontology handle edge cases ([#89]).

### Security

- The document WebSocket requires a token, and conversations are kept per user.
- Sign-in attempts are always counted per address, and an upload without a valid token is refused before it is read.
- The web app is served with a Content-Security-Policy.
- Production refuses the default `SECRET_KEY` of `docker-compose.yml` as well.
- Deleted text is overwritten in the SQLite database. The first start also removes what older versions left in it ([#97]).
- axios, Vite and semver are updated for published advisories, and CI fails on a new one ([#90]).

[Unreleased]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/commits/main
[#46]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/46
[#49]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/49
[#51]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/51
[#58]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/58
[#59]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/59
[#60]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/60
[#61]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/61
[#62]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/62
[#63]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/63
[#64]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/64
[#65]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/65
[#70]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/70
[#71]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/71
[#72]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/72
[#74]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/74
[#75]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/75
[#76]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/76
[#77]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/77
[#78]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/78
[#80]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/80
[#81]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/81
[#82]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/82
[#83]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/83
[#84]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/84
[#85]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/85
[#86]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/86
[#87]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/87
[#88]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/88
[#89]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/89
[#90]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/90
[#91]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/91
[#95]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/95
[#96]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/96
[#97]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/97
[#99]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/99
