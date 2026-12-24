<a id="top"></a>

<div align="center">

# Roneira

**Search, compare and question your own documents on your own machine, with the file and page behind every result.**

For people who want to check what a document says, and developers who want a small, readable RAG app.

[![CI](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-blue.svg)

[Quick start](#quick-start) · [Usage](#usage) · [Features](#features-and-limits) · [How it works](#how-it-works) · [Settings](#settings) · [Alternatives](#alternatives) · [Docs](docs/README.md)

<img src="docs/assets/chat.png" width="860" alt="The Ask page: a question about a lease, the answer, and the list of source files with page numbers and match scores">

<sub>Real answer from Llama 3.2 3B, running locally. The leases are fictional.</sub>

</div>

## Why Roneira

- **You can check it.** Every answer lists its passages with file and page, and the original file is one click away.
- **It says when something is missing.** Without the language model you still get search and sources. Without the search
  model it falls back to keywords. The app tells you both times.
- **Your files stay with you.** Documents, search vectors and accounts live in your database and folders. Text goes only
  to the Ollama address that you set.
- **You can read the code.** One FastAPI process and one React app, with SQLite by default. No separate vector database,
  queue or API key.

## Quick start

You need Python 3.11 to 3.13 and Node.js 22.12 or newer.

**1. Install**

```bash
git clone https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system.git roneira
cd roneira
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm ci
cp .env.example .env
```

> [!TIP]
> On Linux without an NVIDIA graphics card, run `export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu`
> before `pip install`. It saves more than 4 GB of graphics libraries.

**2. Start the API, and in a second terminal the web app**

```bash
uvicorn backend.main:app
```

```bash
npm run dev
```

The first start also downloads two search models, about 180 MB together. Searches wait until they are ready.

**3. Load the sample documents**, in a third terminal

```bash
source .venv/bin/activate
python scripts/load_samples.py
```

The script names each file and what is not working yet. It pauses once, because the API accepts 20 uploads a minute.
Then you should see:

```text
22 indexed, 0 failed, 0 rejected
42 searchable chunks in the index.
```

If the search models could not be downloaded, this takes a minute or two longer and a note says that search is
keyword-only.

<details>
<summary>See it in the terminal</summary>

<img src="docs/assets/quickstart.gif" width="760" alt="Terminal recording: the readiness check answers, then the ten sample invoices are uploaded and indexed">

Recorded with [quickstart.tape](docs/assets/quickstart.tape), which loads only the ten invoices.

</details>

Open <http://localhost:3000>, sign in as `demo` with password `demo`, and ask *"What is the total due on INV-2025-1001?"*
`INV-2025-1001.pdf`, page 1, should be the first source.

For written answers and summaries, also [install Ollama](docs/DEPLOYMENT.md#ollama). Everything else works without it.

> [!WARNING]
> `demo` / `demo` and `admin` / `admin123` are public passwords, for your own machine only. Change them, and read
> [what is not defended against](docs/SECURITY.md#what-is-not-defended-against), before anyone else can reach the server.
> No outside security firm has reviewed this project.

<details>
<summary><strong>Windows, make, Docker and dev containers</strong></summary>

**Windows PowerShell:** use `py -m venv .venv`, `.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env`.

**make** (Linux and macOS): `make install`, then `make dev-api`, `make dev-web` and `make samples`, each in its own terminal.

**Docker:** starts the API, the web app and PostgreSQL for development, on the same ports.

```bash
docker compose up --build
```

Add `--profile observability` for Prometheus (port 9090) and Grafana (port 3001). For real use, follow the
[deployment guide](docs/DEPLOYMENT.md).

**Dev container:** `.devcontainer/` installs everything, Tesseract included. Continue with step 2.

</details>

<p align="right"><a href="#top">Back to top</a></p>

## Usage

<img src="docs/assets/demo.gif" width="860" alt="Two leases are uploaded, a question is typed, and the answer appears with its sources">

<sub>Recorded in the real app. The waiting is cut: 119 seconds of processing and 21 seconds of answering, on a busy machine with four processor cores and no graphics card.</sub>

### Compare two documents

Open a document, choose another one and press **Compare**. No language model takes part, so nothing is made up.

<img src="docs/assets/compare.png" width="860" alt="Comparison of two leases: counts of changed, added and removed paragraphs, then each change with the old text struck through above the new text">

<details>
<summary><strong>What a document page shows</strong></summary>

<img src="docs/assets/document.png" width="860" alt="Document page: a warning about possible personal data, a summary, extracted email, phone number and amounts, the text, and a box for questions about this document">

</details>

### Use the API

With the samples loaded, sign in and search:

```bash
TOKEN=$(curl -fsS http://localhost:8000/api/auth/token -d "username=demo&password=demo" \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")

curl -fsS http://localhost:8000/api/search \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query": "What is the total due on INV-2025-1001?", "top_k": 1}'
```

The answer, with IDs and some metadata left out and the text shortened:

```json
{
  "query": "What is the total due on INV-2025-1001?",
  "results": [
    {
      "content": "INVOICE\n\nQuantum Industrial Systems Invoice #: INV-2025-1001 ...",
      "score": 0.41332316398620605,
      "metadata": { "filename": "INV-2025-1001.pdf", "page_number": 1 }
    }
  ],
  "total_results": 1,
  "embeddings_are_real": true
}
```

`embeddings_are_real` is `false` when the search model did not load and only keywords were matched. `POST /api/chat` returns
an answer with its sources, and `"grounded": false` when no answer was written from your documents.

Every route is in the reference at <http://localhost:8000/api/docs> while the API runs. Production turns that page off.

> [!IMPORTANT]
> Check the page before you rely on an answer. While making the pictures above, we asked for the new rent. The model wrote
> that it "will remain the same", and cited two leases that say $1,450 and $1,525. A `grounded` answer was written from
> your documents. That does not make it right.

<p align="right"><a href="#top">Back to top</a></p>

## Features and limits

| Feature | Limit |
|---|---|
| **Search** by meaning and keywords, in all documents or one | A passage of about 1,000 characters is the unit, not a sentence |
| **Written answers** with sources | Needs Ollama. Answers arrive in one piece |
| **Comparison** of two documents, paragraph by paragraph with pages, without a language model | Up to 200 changes. Layout and pictures are ignored |
| **PDF, Word, text, Markdown, CSV and images** | PDF tables become plain text |
| **OCR** for scans, with a list of the pages it could not read | Needs Tesseract. English only, up to 50 pages per document |
| **Details**: emails, phone numbers and amounts, and a count of possible personal data | Pattern matching: it misses things, and nothing is redacted |
| **Export** to Markdown | |
| **Separate libraries** for the two accounts, `demo` and `admin` | No registration, sharing, roles or single sign-on |

> [!NOTE]
> Run one server process. Conversations are kept in its memory, so they are lost on a restart. Documents are not.

[Troubleshooting and limits](docs/TROUBLESHOOTING.md) has the full list and common problems.

## How it works

```mermaid
flowchart LR
    B([Browser]) --> W[React app]
    W -->|/api| A[FastAPI<br/>sign-in, limits]
    A --> P[Processing<br/>text, OCR, details]
    A --> C[Search and chat]
    P --> D[(SQLite or PostgreSQL<br/>text, pages, search vectors)]
    P --> F[(Original files)]
    C --> D
    C -.->|optional| O[Ollama]
    P -.->|optional| O
```

Search compares the question with every passage that the user owns, so it cannot skip one. Then keywords and a second
model put the best passages first.

<details>
<summary><strong>What happens during an upload and a question</strong></summary>

```mermaid
sequenceDiagram
    actor You
    participant API
    participant DB as Database
    participant LLM as Ollama (optional)
    You->>API: Upload a file
    API-->>You: Accepted, processing starts
    API->>API: Read the text page by page, with OCR for scans
    API->>LLM: Summarise
    API->>DB: Save text, pages, details and search vectors
    You->>API: Ask a question
    API->>DB: Passages from your own documents
    API->>API: Compare all of them, keep the best
    alt Ollama is available
        API->>LLM: Question and numbered passages
        LLM-->>API: Answer
        API-->>You: Answer and sources
    else Ollama is missing or fails
        API-->>You: Sources only, and the reason
    end
```

</details>

The [architecture guide](docs/ARCHITECTURE.md) explains storage, ranking and what happens when a part fails. It also has
[measured results](docs/ARCHITECTURE.md#measured) for the ranking.

<p align="right"><a href="#top">Back to top</a></p>

## Settings

Everything has a default. These are the ones people change, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `DEMO_USER_PASSWORD`, `ADMIN_USER_PASSWORD` | `demo`, `admin123` | Passwords of the two accounts |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model for answers and summaries |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama runs |
| `DATABASE_URL` | SQLite file | PostgreSQL also works |
| `MAX_FILE_SIZE` | 50 MB, in bytes | Largest upload |
| `RETAIN_SOURCE_FILES`, `SOURCE_RETENTION_DAYS` | `true`, 30 | Whether original files are kept, and for how long |

[.env.example](.env.example) explains every setting. Production checks its own at startup:
see the [checklist](docs/DEPLOYMENT.md#pre-flight-checklist).

## Alternatives

Larger projects do more. Pick by what you need:

| If you want | Look at |
|---|---|
| A desktop app, or many model providers | [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) |
| Citations highlighted inside the PDF | [kotaemon](https://github.com/Cinnamon/kotaemon) |
| Tables and page layout understood | [RAGFlow](https://github.com/infiniflow/ragflow) |
| An archive with tags and email import | [Paperless-ngx](https://github.com/paperless-ngx/paperless-ngx) |
| Connectors to company tools, and single sign-on | [Onyx](https://github.com/onyx-dot-app/onyx) |
| A small app that compares documents, shows its sources and says what is not working | Roneira |

Sources and dates are in the [product requirements](docs/product/PRD.md#3-landscape).

## Project map

```text
backend/      FastAPI app: routers, services, repositories, tests
src/          React web app
migrations/   Database changes (Alembic)
deployment/   nginx, Prometheus, Grafana and hosting files
docs/         Guides, product decisions, sample documents
research/     Separate evaluation and test-data tools
scripts/      Load samples, measure search quality
```

## Roadmap and contributing

The [roadmap](docs/product/PRD.md#7-roadmap) and [open issues](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues)
show what is next. [Feature decisions](docs/product/PRD.md#6-feature-decisions) say what was turned down, and why.

New here? Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick a
[good first issue](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/labels/good%20first%20issue).
To report a security problem, [read this first](docs/SECURITY.md#reporting-a-vulnerability). Don't describe it in an issue.

<details>
<summary>Contributors and star history</summary>

[![Contributors](https://contrib.rocks/image?repo=aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system)](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/graphs/contributors)

[![Star history chart](https://api.star-history.com/svg?repos=aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system&type=Date)](https://star-history.com/#aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system&Date)

</details>

## License

[MIT](LICENSE)

<p align="right"><a href="#top">Back to top</a></p>
