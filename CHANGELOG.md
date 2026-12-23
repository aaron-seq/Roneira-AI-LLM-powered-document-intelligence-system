# Changelog

Changes that people who use or run Roneira will notice. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). There is no tagged release yet.

## [Unreleased]

### Added

- Dashboard: move through pages of documents and filter them by status. Viewer: delete the open document ([#85]).
- Upload: the page shows the server's accepted types, size limit and OCR status, and a failed upload can be retried ([#62], [#86]).
- Chat stays on screen when you visit another page, and says that the server forgets it on restart ([#87]).
- The upload page and the viewer name scanned pages that were not read. The upload page says why OCR is off, and health says why the language model is unavailable ([#76], [#77]).
- `POST /api/documents/{id}/index` applies `chunk_size` and `chunk_overlap`, and uses the stored text when `content` is missing ([#78]).

### Changed

- `WORKERS` above 1 stops the server at start-up, on PostgreSQL too, because the search index and chat memory live in one process ([#72]).
- Production refuses an empty `ALLOWED_HOSTS` ([#60]).
- `npm run dev` listens on this machine only. Use `npm run dev -- --host` to open it to your network ([#87]).
- Regenerating an earlier answer removes the later turns, after asking ([#63]).
- The Markdown export says that it is not redacted. It always contained the document's own text ([#65], [#95]).

### Removed

- Upload form fields `extract_tables` and `extract_images`, and the chat field `stream`. None of them did anything ([#87]).

### Fixed

- Start-up: comma-separated settings, `postgres://` addresses, the container health check with a domain-only host list, and the data folder's owner ([#58], [#59], [#60], [#72]).
- The web container calls the API through its own address instead of `localhost:8000` ([#70]).
- Rate-limited and rejected requests carry CORS and security headers and a correlation ID ([#71]).
- Search: other users' documents no longer push yours out of the results, a search limited to chosen documents finds them, and keyword-only search matches on shared words ([#64], [#96], [#99]).
- Deleting a document during processing leaves no chunks or vectors, and a delete that fails says so and can be repeated ([#65]).
- Documents that a restart interrupted are marked failed instead of staying in progress ([#95]).
- Page citations, chunk overlap and pages that hold only markup ([#74]).
- Text files that are not UTF-8, very large images and oversized Word files are handled or refused with a reason ([#76]).
- Comparison keeps pages apart and counts every change ([#80]).
- Chat settings reach the model, a late answer cannot land in another chat, and an answer from a failed model call is never marked as grounded ([#61], [#63], [#77]).
- You stay signed in when the server is briefly unavailable, and errors show the server's reason ([#83]).
- Document lists load without reading every document's text ([#81]).
- Search questions are no longer altered by the personal-data filter ([#82]).
- The chat message box stays inside the window, and text contrast meets WCAG AA ([#84]).

### Security

- Chroma's anonymous telemetry is off ([#73]).
- axios, Vite and semver are updated for published advisories ([#90]).
- Deleted text is overwritten in the SQLite database. Chroma can keep some for a while; [docs/SECURITY.md](docs/SECURITY.md) says how to erase it ([#97]).

[Unreleased]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/commits/main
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
[#73]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/73
[#74]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/74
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
[#90]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/90
[#95]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/95
[#96]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/96
[#97]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/97
[#99]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/99
