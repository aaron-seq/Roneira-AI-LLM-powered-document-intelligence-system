# Project status

Last updated 2026-12-23. Work and decisions live in [issues](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues), [milestones](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestones) and [pull requests](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pulls); the reasons are in the [product requirements](PRD.md).

## Where things stand

- [Pull request 100](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pull/100) (`claude/epic-bell-bhg4kt`) holds the work of Milestones 1, 2 and 3. It is not merged, and `main` is still at `ef80325`.
- Issues stay open until it is merged.
- [Issue 56](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/56) needs the owner: turn on private vulnerability reporting in the repository settings.

## Last full check

Linux, Python 3.13, at `5dab1fe`, on 2026-12-23.

| Check | Result |
|---|---|
| Backend tests | 718 passed, 2 skipped (no cross-encoder here) |
| Research tests | 195 passed |
| Frontend tests, types, lint | 107 passed, clean |
| Ruff, mypy | Clean |

Not checked on this machine: search with the real models, and screen readers.

## To continue

1. Read the pull request's CI result and review comments.
2. After the merge, close the issues it fixes, and record one start on a clean machine for Milestone 1.
3. Answer the [owner questions](PRD.md#8-success-measures-and-open-questions).
