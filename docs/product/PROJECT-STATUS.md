# Project status and continuation

Last updated 2026-12-22. Work and decisions live in [GitHub issues](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues), [milestones](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestones) and [pull requests](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pulls). [Product requirements](PRD.md) holds the reasons.

## Where things stand

- `main` is at `ef80325`. Milestones 1 and 2 are implemented on `feat/v8-milestone1-2-stabilization` and not merged.
- Not in this branch: [#49](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/49) (models in the Docker image), [#75](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/75) (WebSocket timestamps, held for a separate change) and Milestone 3, apart from the npm updates and two CI checks of [#90](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/90).
- Issues stay open until the pull request is merged.

## Last full check

Windows 11, Python 3.13, at `9871783`, on 2026-12-22.

| Check | Result |
|---|---|
| Backend tests | 431 passed, 5 skipped (no Tesseract or cross-encoder here) |
| Research tests | 130 passed |
| Frontend tests, types, lint, build | 81 passed; types clean; 0 lint errors, 1 warning; build has no `localhost:8000` |
| Ruff, mypy, Alembic upgrade and drift, `npm audit` (production) | Clean |

Not checked on this machine: Docker images, nginx and Gunicorn at runtime, PostgreSQL, OCR with Tesseract, answers from a language model, search with a real embedding model, and screen readers. CI covers the backend image, OCR and a real embedding model.

## To continue

1. Fetch, then compare the branch and its pull request with the commits above.
2. Read the pull request's CI result and review comments first.
3. After the merge, close the issues it fixes and record one clean-machine start for Milestone 1.
4. Answer the owner questions in [section 8 of the requirements](PRD.md#8-success-measures-and-open-questions). They decide what Milestone 2 still needs.

[CONTRIBUTING.md](../../CONTRIBUTING.md) lists the validation commands.
