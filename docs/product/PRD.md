# Product requirements

Roneira is a self-hosted app for asking questions of your own documents and checking the answers.
This page says who it is for, what it must do, what it will not do, and how sure we are of each claim.

- **Reviewed:** 2026-12-24, against commit `b1c9be5` on `claude/epic-bell-bhg4kt`.
- **Drafted by:** an AI agent, from the code, the GitHub issues and public sources. No person has reviewed it, and the
  owner has not accepted it yet.
- **Ids:** GitHub issues cite the `FR-`, `NFR-`, `PRIN-`, `NONG-`, `POS-` and `FEAT-` ids defined here. `GAP-` and `CLM-`
  ids are explained only in the issues that use them.

## 1. Problem and who it is for

People keep facts in PDFs, Word files and scans. Finding one fact means opening files one by one.
A chat tool can answer faster, but the reader still has to check the answer. That is hard when the
tool doesn't show the page, or doesn't say when a part of it has failed.

**POS-001 (positioning).** Roneira is a single-node, MIT-licensed, self-hosted app for document search,
comparison and cited question answering. It is for developers who evaluate retrieval-augmented generation (RAG)
and for people who self-host for themselves. A language model is optional.

| Segment | Job | Today's workaround | Evidence |
|---|---|---|---|
| **Seg 1.** One person who self-hosts | Find and check a fact in their own files, on their own machine | File search, or an archive such as Paperless-ngx (assumption) | Weak. Similar projects are popular, but nobody has asked for this one |
| **Seg 2.** Developer or RAG evaluator | Run a small, readable RAG app and see why it gave an answer | Scripts built from parts such as Ollama and ChromaDB | Weak, by proxy: survey data on AI-agent tools, not on this product |
| **Seg 3.** Small team | Share one document set | Multi-user tools such as AnythingLLM or kotaemon | Weak. Not a target now (NONG-001) |
| **Seg 4.** Regulated company | Search company data under central access rules | Products with SSO and connectors, such as Onyx | Assumption. Poor fit today |

Seg 1 and Seg 2 are the target. Seg 3 and Seg 4 are listed so that requests from them are recognised and not
mistaken for core needs.

## 2. Evidence and limits

**There are no user interviews and no usage data.** Nothing below shows that people want this product.

Grades: **Observed** means we checked the fact itself. **Reported** means someone else measured or said it and we read
their account. **Assumption** means we have no direct evidence. All sources were accessed on 2026-12-22.

| Claim | Grade | Source and limit |
|---|---|---|
| Developers say sources matter when they decide whether to trust an AI answer: 52.1% "very important", 26.5% "important" (n = 13,945) | Reported | [Stack Overflow 2026, Knowledge](https://survey.stackoverflow.co/2026/knowledge). Self-selected developers; a stated opinion, not behaviour |
| Among developers who use or develop AI agents, 51.1% used Ollama (n = 3,758) and 19.7% used ChromaDB (n = 3,398) | Reported | [Stack Overflow 2025, AI](https://survey.stackoverflow.co/2025/ai). A small subgroup. The 2026 lists we opened omit both tools |
| Page-level citations can break in mature tools too | Reported | [Open WebUI #35108](https://github.com/open-webui/open-webui/issues/35108), one report, now closed |
| Some self-hosted users ask for single sign-on | Reported | [AnythingLLM #7306](https://github.com/Mintplex-Labs/anything-llm/issues/7306), one open request. It says nothing about Roneira |
| Outside interest in this repo is small: 2 stars, 3 forks, no issues from outside accounts, 5 pull requests from 2 outside accounts | Observed | [Repository](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system). Pull requests show contributor interest, not use |
| On the sample set, the right document comes first for 69% of questions and in the top three for 92% (MRR 0.814) | Observed | [Architecture](../ARCHITECTURE.md#measured). 13 questions by the author, aimed at 5 of the 22 synthetic files; measured by CI on 2026-12-24 with all models. [PR #41](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pull/41) had reported 77%, 100% and 0.859 with older indexing code |

| Assumption | How to test it |
|---|---|
| Target users will open a cited page to check an answer | Watch five people from Seg 1 or Seg 2 answer set questions. Count who opens the source |
| Search, compare and export are useful with no language model | Give the same people a task with Ollama switched off. Ask what they could not do |
| Someone would pick this over a larger project | Ask people who already run one from section 3 to try both on their own files and say which they keep |
| One node is enough for the target users | Ask how many documents they hold. Load that many and record search time and memory |
| Retrieval quality holds outside the sample set | Have someone else write questions for documents the author has not seen, then run `scripts/eval_retrieval.py` in the same way |

## 3. Landscape

These projects overlap with the job above. Figures come from the GitHub API, and features from each project's own
repository or docs, on 2026-12-22. The last column describes this repo only. We did not check whether the others
can do the same, so it is not a claim that they can't.

| Project and licence | Activity | What it does better | What Roneira does |
|---|---|---|---|
| [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm), MIT | 69.5k stars; v1.21.0 (2026-12-11); pushed 2026-12-22 | Desktop apps, a built-in local model engine, many model providers, and roles in its Docker version. Its [query mode](https://github.com/Mintplex-Labs/anythingllm-docs/blob/main/pages/features/chat-modes.mdx) says when it finds nothing | Labels whether an answer had retrieved passages behind it, without checking the answer against them. Says when search fell back to keywords |
| [kotaemon](https://github.com/Cinnamon/kotaemon), Apache-2.0 | 26.0k stars; v0.12.0 (2026-05-31); pushed 2026-07-14 | Highlights citations in an in-browser PDF viewer, answers over tables and figures, has private and public collections, and warns on low relevance | Cites file and page and offers the original for download. PDF tables become plain text |
| [Open WebUI](https://github.com/open-webui/open-webui), [own licence](https://github.com/open-webui/open-webui/blob/main/LICENSE) with branding limits | 161.7k stars; v0.14.3 (2026-12-18); pushed 2026-12-21 | [Opens a citation](https://github.com/open-webui/docs/blob/main/docs/features/knowledge/index.mdx) beside the chat at the cited page when known; roles, permissions and groups | A smaller scope: documents only, under MIT |
| [Paperless-ngx](https://github.com/paperless-ngx/paperless-ngx), GPL-3.0 | 49.5k stars; v3.6.3 (2026-12-21); pushed 2026-12-22 | A full archive: tags, saved views, email import, OCR in over 100 languages, permissions, and [opt-in chat](https://github.com/paperless-ngx/paperless-ngx/blob/main/docs/index.md) | Compares two documents paragraph by paragraph. It is not an archive and has no tags |
| [PrivateGPT](https://github.com/zylon-ai/private-gpt), Apache-2.0 | 57.7k stars; v1.0.1 (2026-06-18); pushed 2026-12-22 | An API layer for building apps: streaming, tools, database and CSV access, retrieval with citations | A web UI for upload, chat, compare and export. Plain search is API-only. PrivateGPT calls its own UI a demonstrator |
| [RAGFlow](https://github.com/infiniflow/ragflow), Apache-2.0 | 95.8k stars; v1.1.0 (2026-12-07); pushed 2026-12-22 | Layout and table recognition, chunks you can see and edit, traceable citations | Plain-text extraction. Shows the cited excerpts |
| [Onyx](https://github.com/onyx-dot-app/onyx), MIT outside its `ee` folders | 33.9k stars; v5.2.9 (2026-12-17); pushed 2026-12-22 | 50+ connectors, and SSO and role-based access for companies | Manual upload and one node. No connectors |

What this means: larger projects already cover breadth. Roneira's possible reason to exist is narrower. It is a small
codebase that shows its sources and says when part of it is not working. Whether people want that is an assumption.

## 4. Principles and non-goals

| Id | Principle |
|---|---|
| **PRIN-001** | Say so when something degrades. A fallback must be visible in the response and in the UI |
| **PRIN-002** | Make every result checkable. Keep the page, text offsets, checksum and original file. Stay useful with no language model |
| **PRIN-003** | Keep one node simple. Don't add settings or services for scale the app can't run. Remove options that do nothing |
| **PRIN-004** | Check document ownership in the data layer. Another owner's document returns 404. Production startup stops on unsafe settings. The personal-data notice shows types and counts, not the matched text |

| Id | Not doing |
|---|---|
| **NONG-001** | Shared workspaces, role-based access, SSO/OIDC, audit logs |
| **NONG-002** | Multi-worker clusters, and connectors to outside services |
| **NONG-003** | Handwriting or skewed-scan recovery, and any promise that prompt injection can't happen |

## 5. Requirements

Status comes from reading the code at the commit above. "In code" means that the behaviour is there and has an automated
test, unless the row says otherwise. [Project status](PROJECT-STATUS.md) records the last test run.

| Id | Requirement | How it is checked | Status | Issues |
|---|---|---|---|---|
| **FR-001** | A clean single-node install starts from the documented settings and reports its health | `test_config.py`, `test_deployment_config.py`, `test_startup_middleware_fk.py`; CI starts the images and `docker compose up` on a fresh machine | In code | [#58], [#59], [#60], [#70], [#71], [#72] |
| **FR-002** | Users can go through their documents, filter them by status or name, open one, and delete it after confirming | `dashboard-indicators.test.mjs`, `client.test.mjs`, `test_document_workflow.py`; manual check of the page | In code. The name filter covers the loaded documents and says so | [#85] |
| **FR-003** | The upload page accepts what the server accepts, explains each failure, and allows a retry | `upload-helpers.test.mjs`, `test_text_extraction.py`, `test_upload_validation.py` | In code. Oversized images are refused when read, not at upload | [#62], [#76], [#86] |
| **FR-004** | Every chat control changes the request. Regenerating an answer drops the later turns, after asking. A question that is still being answered can't mix with the next one | `chat-helpers.test.mjs`, `test_rag_grounding.py`; manual check of the prompt | In code | [#61], [#63] |
| **FR-005** | Search looks only at the owner's or chosen documents, and compares all of them. Without an embedding model, a passage that shares a meaningful word with the question can still be found | `test_rag_pipeline_m2.py`, `test_document_workflow.py` | In code | [#64], [#96], [#99] |
| **FR-006** | Deleting a document, or failing to process it, leaves no text or vectors behind. A delete that can't finish says so, and a failed re-index keeps the previous index | `test_document_workflow.py`, `test_index_failures.py`, `test_startup_middleware_fk.py` | In code. PostgreSQL needs `VACUUM FULL` to clear its files; see [Security](../SECURITY.md#deletion) | [#65], [#78], [#97] |
| **FR-007** | The browser waits longer than the default model timeout, and shows the server's reason for an error | `errors.test.mjs`, `pages/chat.test.tsx`, `pages/session.test.tsx` | In code. Chat waits a fixed 300 s, as nginx does. That does not follow `OLLAMA_TIMEOUT` (120 s by default) | [#83] |
| **FR-008** | Compare and export make no language-model call; an export can contain a summary a model wrote earlier. Page citations match the source. The upload API accepts no option it ignores | `test_document_comparison.py`, `test_document_export.py`, `test_rag_pipeline_m2.py` | In code | [#74], [#80], [#87] |
| **FR-009** | Chat survives moving between pages, and the UI says that server memory clears on restart | `chat-helpers.test.mjs`, `pages/chat.test.tsx`; manual page change and server restart, done on 2026-12-22 | In code | [#87] |
| **NFR-001** | Never hide `grounded`, `embeddings_are_real`, `summary_source` or a degraded health state. A failed model call is never marked grounded | `test_rag_grounding.py`, `test_model_health.py` | In code | [#77] |
| **NFR-002** | The app answers liveness checks before models load. After a restart, no document stays in `processing` for ever | `test_startup_latency.py`, `test_persistence.py`; CI starts an image that contains the models without a network | In code. Interrupted documents become `failed` at the next start; they are not retried | [#49], [#95] |
| **NFR-003** | Database changes go through migrations. New dependencies need a stated reason | `alembic check` in CI, `test_migrations.py`; review | In code | [#46], [#91] |
| **NFR-004** | Core user paths have regression tests that run in CI | Backend tests, and every file in `tests/frontend/`, of which `pages/` opens the whole app | In code. The page tests run in jsdom, which has no layout. What needs a real browser is checked by hand | [#50], [#90] |

Not linked to one requirement, and also in code: telemetry [#73], WebSocket updates [#75], list loading [#81], query
handling [#82], layout and contrast [#84], dashboards and alerts [#88], research tools [#89]. [#79] no longer applies.

## 6. Feature decisions

**AI agents made these decisions, without users.** Each still needs the owner's acceptance. The triggers come from the
issues, except where marked "proposed here". [#92] and [#93] are already closed as not planned.

| Feature | Decision | Strongest argument against | What would change it |
|---|---|---|---|
| **FEAT-001** Document library, viewer links and delete ([#85]) | Build now | Delete is permanent and leaves no record of who removed what | Add server-side name search if people often hold more than 100 documents |
| **FEAT-002** Upload for every supported format ([#86]) | Build now | More formats mean more ways to fail. Images can't be read without Tesseract | Proposed here: drop a format if its files mostly fail to extract |
| **FEAT-003** Streaming answers ([#87]) | Solve differently: remove the simulated stream and wait up to 300 s | On a slow local model, people watch a blank wait | Three or more reports of slow first words |
| **FEAT-004** PDF table extraction ([#87]) | Solve differently: remove the options that did nothing | 10 of the 22 sample files are invoices, and flattened tables make number questions harder | A failed evaluation on multi-page tables, plus a design that avoids duplicate text |
| **FEAT-005** Redaction before indexing ([#87]) | Solve differently: tell users that stored text and the index are not redacted | People who must clean text before indexing can't use the app | Proposed here: a tested method with a known miss rate that the owner accepts |
| **FEAT-006** Saved chat history ([#87]) | Solve differently: keep the chat in the browser tab and say that server memory is temporary | A restart still loses the server's history | A stored format that keeps citations, and a rule for how long to keep chats |
| **FEAT-007** Collections, shared workspaces, roles and SSO ([#92]) | Reject | AnythingLLM, kotaemon, Open WebUI and Onyx all offer some of this | Real requests from multi-user setups. For simple tags: users who manage more than 100 documents |
| **FEAT-008** Connectors to Google Drive, Slack or Confluence ([#93]) | Reject | Manual upload is tedious when files already live in those tools | Proposed here: repeated requests from target users, and a background job queue that survives restarts |

## 7. Roadmap

These are the GitHub milestones. There are no dates.

- **[M1](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestone/1),
  "New users can boot, configure, and run Roneira reliably".** Built, in [pull request 100].
- **[M2](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestone/2),
  "Users can upload, inspect, search, chat, and delete documents accurately".** Built, in the same pull request.
- **[M3](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/milestone/3),
  "Operators and maintainers have accurate observability, clean research tools, and CI hygiene".** Built, except a private
  channel for security reports ([#56]), which only the owner can switch on.
- **Next, proposed:** the owner's answers in section 8, then the five-person test in section 2.
- **Later, only if a trigger in section 6 is met:** streaming (FEAT-003), table extraction (FEAT-004), saved chat (FEAT-006).

## 8. Success measures and open questions

The project collects no usage data, so each measure is something a person can run or count.

| Measure | How to check it | Today |
|---|---|---|
| A new user gets a cited search result by following the README only | Clean machine, one pass each for local Python and Docker. Note every step that fails | CI does the Docker way on a fresh machine for every pull request. No person has done it yet; an AI agent following only the docs got there on 2026-12-22 |
| Each cited page contains the cited passage | Ask the sample questions, open every citation, count the misses | Not recorded |
| The app says when the model is down | Stop Ollama during a session. Health shows degraded and no answer is marked grounded | Done on 2026-12-24 with a real model |
| Retrieval does not get worse | Rerun `scripts/eval_retrieval.py` before and after a ranking change | [Architecture](../ARCHITECTURE.md#measured) has the figures, and CI prints them for every pull request |
| Every "in code" row in section 5 passes its tests | A green CI run on `main` | See the [CI runs](https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/actions/workflows/ci.yml?query=branch%3Amain) |
| People outside the project use it | Count issues from outside accounts that describe real use | None |

**Questions for the owner**

1. Do you accept, change or reject each decision in section 6?
2. Which segment comes first, Seg 1 or Seg 2? They want different things: easy setup, or visible internals.
3. Documents interrupted by a restart are marked failed ([#95]). Is that enough, or should they be retried?
4. The name filter in [#85] covers the documents already loaded. Is that enough, or should the server search all of them?
5. The README on `main` lists streaming, table extraction, redaction, collections, workspaces and connectors as future
   work. Section 6 rejects or replaces them, and the new README points there. Is that right?
6. The WebSocket in [#75] works, but the web app asks for the status repeatedly instead. Keep it for other clients, or remove it?
7. Will you run the five-person test in section 2 before any "Later" work starts?

[pull request 100]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/pull/100
[#46]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/46
[#49]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/49
[#50]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/50
[#56]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/56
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
[#75]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/75
[#76]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/76
[#77]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/77
[#78]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/78
[#79]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/79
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
[#92]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/92
[#93]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/93
[#95]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/95
[#96]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/96
[#97]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/97
[#99]: https://github.com/aaron-seq/Roneira-AI-LLM-powered-document-intelligence-system/issues/99
