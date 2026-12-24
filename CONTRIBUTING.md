# Contributing

Bug reports, documentation fixes and code are welcome. For a larger change, open an issue first. The
[feature decisions](docs/product/PRD.md#6-feature-decisions) say what was turned down and why.
Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Setup

Follow the [quick start](README.md#quick-start). Never commit credentials, databases, uploads or real documents.

## Before you open a pull request

On Linux and macOS, `make check` runs every check below, and `make help` lists the other shortcuts. The commands are:

```bash
pytest
pytest tests/ --no-cov
ruff check backend/ research/ migrations/ tests/ scripts/
ruff format --check backend/ research/ migrations/ tests/ scripts/
mypy backend/core backend/api backend/repositories --ignore-missing-imports --no-strict-optional --follow-imports=silent
alembic upgrade head && alembic check
npm test && npm run type-check && npm run lint && npm run build
```

Set `DATABASE_URL` to a throwaway database before the Alembic commands. CI also starts the server, builds both Docker
images and checks the dependencies for known vulnerabilities.

To see what is in the web bundle, run `ANALYZE_BUNDLE=true npm run build` and open `dist/stats.html`.

## What a good change looks like

- It has a test that fails without it. The test checks what a user or client would see, and also what must not happen,
  such as data shown to another user.
- When part of the system is missing, the response and `/api/health` say so. A failure never looks like a good answer.
- Comments give the reason for something, not a repetition of the code.
- The documentation and [.env.example](.env.example) match. Each topic has [one document](docs/README.md); link to it
  instead of explaining it again.

[Architecture](docs/ARCHITECTURE.md) explains how the parts fit together. New settings go in `backend/core/config.py`, and
changes to the tables need a [migration](migrations/README.md).

## Tests

| Where | What it covers |
|---|---|
| `backend/tests/` | The real app with a temporary database and folders. At least 70% of the lines must be covered |
| `tests/` | The tools in `research/` |
| `tests/frontend/` | The web pages and the logic behind them, with Vitest. Only the network is replaced |

Tests that need Tesseract or a search model are skipped where it is missing; CI has Tesseract. Say in the pull request what
was skipped. Use made-up data, and never weaken a check to make it pass.

## Good first tasks

Nobody works on these yet. Open an issue that says which one you take, so that two people don't do the same.

| Task | Where to start | Done when |
|---|---|---|
| Read scans in other languages | `backend/common/ocr.py`, `backend/core/config.py` | A setting names the Tesseract languages, a missing language is reported at startup, and English stays the default |
| Search documents by name on the server | `list_documents` in `backend/api/routers/documents.py`, `src/pages/Dashboard/` | A name filter also finds documents that the page has not loaded |
| Save a comparison from the document page | `src/pages/DocumentViewer/`, `src/api/documents.ts` | A button next to the result saves the Markdown that `GET /api/documents/compare?fmt=markdown` already returns, and a page test covers it |
| Dark mode | `src/styles/palette.ts`, `src/styles/globalStyles.ts` | The page follows the system setting, and `theme-contrast.test.mjs` covers both |
| Measure search on your own documents | `scripts/eval_retrieval.py` | The script reads a folder and a file with questions, and the sample questions stay the default |
| Find bank account numbers (IBAN) in the personal-data check | `build_insights` in `backend/services/document_insights.py` | Numbers with a valid checksum are counted, others are not |
| Try the quick start on Windows and macOS | `README.md`, `docs/TROUBLESHOOTING.md` | The steps are corrected, and the pull request says which versions you used |
| Try the dev container in GitHub Codespaces | `.devcontainer/` | It starts without changes, and the README has a badge for it |

## Reporting things

Use the issue forms for bugs and ideas. Report security problems [as described here](docs/SECURITY.md#reporting-a-vulnerability),
not in a public issue.

## Troubleshooting

See [Troubleshooting and limits](docs/TROUBLESHOOTING.md).
