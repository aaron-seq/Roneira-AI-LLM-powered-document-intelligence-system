# Troubleshooting and limits

Open `/api/health` first (<http://localhost:8000/api/health> on your own machine). It names each part that is not
working and why. For a failed request, search the server log for the `X-Correlation-ID` of its response.

## Common problems

| What you see | What to do |
|---|---|
| Chat lists sources but writes no answer | Ollama is not running or lacks the model. Compare `ollama list` with `OLLAMA_MODEL`, and check `OLLAMA_BASE_URL`. In a container, `localhost` is the container; see [Ollama](DEPLOYMENT.md#ollama) |
| Answers take too long or stop with a timeout | Use a smaller model in `OLLAMA_MODEL`, or raise `OLLAMA_TIMEOUT` up to 300 seconds |
| Search finds only exact words, and `embeddings_are_real` is `false` | The search model did not load. The `embeddings` entry in `/api/health` gives the reason. The first start needs access to `huggingface.co` |
| `/api/health/ready` stays at 503 | The search model is still being downloaded (about 180 MB), or the database cannot be reached. Without a network and without the model it takes about half a minute, then the API answers with keyword search until it is restarted |
| A scan or image is refused | Install Tesseract (`sudo apt-get install tesseract-ocr` or `brew install tesseract`) and restart the API. If it is not on the `PATH`, set `TESSERACT_PATH` |
| A document is "too large or too complex to read", or stays "queued" | See [Reading files](#reading-files) below |
| A document says that some pages were not read | See the [OCR limits](#documents) below |
| A document failed after a restart | Processing does not continue after a restart. Upload the file again |
| Uploads end with error 413 | Raise `MAX_FILE_SIZE`, and [the proxy's limit](DEPLOYMENT.md#behind-a-proxy) with it |
| "Rate limit exceeded" for everyone at once | The server sees only the proxy's address. Set [`FORWARDED_ALLOW_IPS`](DEPLOYMENT.md#behind-a-proxy) |
| Startup stops with a list of settings | Production refuses unsafe settings. Fix each one named; the [checklist](DEPLOYMENT.md#pre-flight-checklist) explains them |
| Startup stops because a migration is missing | Run `alembic upgrade head`; see [Database migrations](DEPLOYMENT.md#database-migrations) |
| Port 8000 or 3000 shows another app | Stop that app, or start the API with `--port` and tell the web app: `VITE_API_BASE_URL=http://localhost:8001 npm run dev` |
| Python imports fail after an update | Run `pip install -r requirements.txt` again in the activated environment |
| Windows: `WinError 206` while installing | Use a shorter folder path. PyTorch has deeply nested files |
| Windows: `uvicorn.exe` is blocked | Run `python -m uvicorn backend.main:app --reload` |
| Windows: Python crashes in Git Bash (`TP_NUM_C_BUFS`) | Use PowerShell or cmd |

## Search or chat leaves something out

| What you see | What to do |
|---|---|
| "2 of your documents cannot be searched yet", or `documents_waiting` above 0 | They are being processed, or their search vectors are being made after an upgrade or a change of model. Wait. If making them failed, `vector_store` in `/api/health` says so, and it is tried again without a restart |
| Error 409 with "cannot be searched" | The question names a document that is still being processed, or whose processing failed. Its status has the reason |
| "The conversation is too long for the language model" | Start a new conversation or ask a shorter question. With enough memory, raise [`OLLAMA_NUM_CTX`](DEPLOYMENT.md#ollama) |
| "This question is too long for the language model" (422) | The question leaves no room for passages. Shorten it, or raise `OLLAMA_NUM_CTX` |
| Chat has forgotten the start of a long conversation | The model gets only the last few messages, up to 2,000 tokens. Repeat what matters in the question |
| `/api/health` says that Ollama is downloading the model | Wait. Answers start by themselves when it is there |
| `reranking` is `starting` or `degraded` in `/api/health` | Search works, only the order of the results is less refined. The first start needs access to `huggingface.co`. `RERANK_RESULTS=false` switches it off |

## Known limits

### The server

- **One process on one machine.** [Scaling](DEPLOYMENT.md#scaling) says why.
- **Conversations are lost** when the server restarts. Documents are not.
- **Two accounts**, `demo` and `admin`. No registration, password reset or shared documents.
- **No job queue.** A restart marks unfinished documents as failed.

### Documents

- **Formats:** PDF, `.docx`, `.txt`, `.md`, `.csv`, PNG, JPEG and TIFF. Not the older `.doc`.
- **Scans** are read in English only. Handwriting and crooked scans are not supported. At most 50 pages per document are
  read this way, and a page that takes longer than two minutes is skipped. The app lists every page it did not read.
- **Tables** in PDFs become plain text. Tables in Word files keep their cells.
- **Written summaries** use the first 4,000 characters of a document. The check for personal data covers the first 200,000.
- **Comparison** goes paragraph by paragraph and lists up to 200 changes. It is refused when it would take longer than
  about 10 seconds, which happens with very long texts that repeat many lines.

### Reading files

- **Limits for one file:** 10 minutes, 5,000,000 characters of text (about 1,500 pages) and, on Linux, 1.5 GB of memory.
  A file that needs more fails with that reason. A long scan keeps the pages that were read in the first 9 minutes, and
  the document lists the others as not read. Split such files into smaller ones.
- **Queue:** two to four files are read at a time, and one user cannot take the last place. The others stay "queued".
- **Word files:** headers, footers and notes are put at the end of the text. Comments, equations, charts, diagrams and
  text that was deleted with tracked changes are left out.
- **Text files** may be in UTF-8, Windows-1252, or UTF-16 and UTF-32 with a byte order mark. A character that cannot be
  read becomes `�`, and the document says how many there are. A damaged one can also look like a letter, such as `ÿ`.
- **Stopping the server** gives documents in progress five seconds to finish.

### Search and answers

- Without the search model, a passage must share a word with the question. Synonyms are not found, and languages written
  without spaces, such as Chinese, mostly find only names and numbers.
- `grounded: true` means that the answer was written from the listed passages, not that it is right.
- Answers arrive in one piece and end at 1,000 tokens. A longer one is marked as cut off.
- [Search vectors](DEPLOYMENT.md#search-vectors-upgrading-and-going-back) gives the tested library size.

[Security](SECURITY.md#what-is-not-defended-against) lists what the app does not protect against.
