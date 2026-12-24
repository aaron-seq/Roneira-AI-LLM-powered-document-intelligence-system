# Project status

Last updated 2026-12-24. Work and decisions live in [issues](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues), [milestones](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestones) and [pull requests](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pulls); the reasons are in the [product requirements](PRD.md).

## Where things stand

- Milestones 1, 2 and 3 are built in [pull request 100](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pull/100). Each issue that it closes has a comment with its criteria and the evidence.
- [Issue 56](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/56) needs the owner: turn on private vulnerability reporting in the repository settings.
- There is no tagged release yet.

## Last full check

Linux, Python 3.13, at `e10d2f2`, on 2026-12-24.

| Check | Result |
|---|---|
| Backend and research tests | 1,197 passed, 2 skipped (no re-ranking model here; CI has it) |
| Web app tests, types, lint, build | 168 passed, clean |
| Ruff, mypy | Clean |
| Docker image and `docker compose up` | Passed in CI |

Not checked: screen readers, macOS and Windows.

## To continue

1. Answer the [owner questions](PRD.md#8-success-measures-and-open-questions).
2. Change the description of the repository on GitHub. It still speaks of Azure AI.
3. Let someone new follow the README on a clean machine and write down every step that fails.
