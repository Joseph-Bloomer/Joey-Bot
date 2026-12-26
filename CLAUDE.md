# CLAUDE.md

## Overview
Joey-Bot is a Flask chatbot with three-tier memory: recent raw messages, semantic
memories in a local Qdrant store, and a rolling per-conversation summary. Chat runs on
local Gemma 4 E4B via Ollama (`CHAT_MODEL`), which also does classification, extraction and
summaries. Other local models (`EXTRA_LOCAL_MODELS`) or a cloud model (Gemini via LiteLLM) can
be picked per message, and web search (Ollama or Tavily) is optional.
Every message goes through a deterministic 7-stage pipeline in
`app/services/orchestrator.py`; `/dashboard` shows each run.

## Running
    python -m venv .venv      # first time only
    .\.venv\Scripts\Activate.ps1   # every new terminal; or call .\.venv\Scripts\python.exe directly
    pip install -r requirements.txt
    ollama serve
    ollama pull huihui_ai/gemma-4-abliterated:e4b && ollama pull nomic-embed-text
    cp .env.example .env      # optional: GEMINI_API_KEY, OLLAMA_API_KEY, TAVILY_API_KEY
    python main.py            # http://localhost:5000
Dependencies live in `.venv`, not the system Python: `No module named 'flask'` means it isn't
active. The test and lint commands below need it too.
`instance/joeybot.db` and `instance/vectordb/` are created on first run. Without a cloud
key the cloud model is not registered; without the key for
`WEB_SEARCH_PROVIDER` (`OLLAMA_API_KEY` by default) web search is unavailable. The app
works without either.

## Tests
    python -m pytest tests/unit -q              # mocks only, no Ollama needed
    python -m pytest tests/test_gatekeeper.py   # live tests need Ollama + CHAT_MODEL
    pip install -r requirements-dev.txt         # dev tools: ruff (pinned)
    python -m ruff check .                      # lint; config in ruff.toml (ruff defaults)
`tests/unit/` is what the hooks run. `pytest tests/` also runs the live gatekeeper
tests.

## Architecture
- `main.py`: Flask routes, service wiring, model registry, lifecycle scheduler, in-memory run history for the dashboard
- `config.py`: all settings and thresholds; loads `.env`
- `app/models/`: `BaseLLM`; `OllamaWrapper` (generate, generate_json, embeddings); `CloudWrapper` (generate only) + `CloudGenerationError`
- `app/services/orchestrator.py`: `ChatOrchestrator`, the pipeline
- `app/services/gatekeeper.py`: classifies memory need
- `app/services/web_search.py`: Ollama or Tavily search (`WEB_SEARCH_PROVIDER`), never raises
- `app/services/retrieval.py`: hybrid dense + BM25 search, RRF fusion
- `app/services/reranker.py`: heuristic candidate scoring, no LLM
- `app/services/chat_service.py`: prompt assembly, rolling summaries, saving chats
- `app/services/memory_service.py`: fact extraction, dedup, vector store writes
- `app/services/memory_lifecycle.py`: background decay, consolidation, pruning
- `app/data/`: SQLAlchemy models (`database.py`), Qdrant wrapper (`vector_store.py`)
- `app/prompts/chat_templates.yaml`: all LLM prompts
- `utils/`: logging, shared math · `static/`, `templates/`: chat UI and dashboard · `tests/unit/`: unit tests

Pipeline stages (`ChatOrchestrator.process_message`):
1. CLASSIFY: gatekeeper labels memory need (NONE/RECENT/SEMANTIC/PROFILE/MULTI/WEB_SEARCH)
2. WEB_SEARCH: web search per `search_mode` off/auto/on; results go into the prompt only
3. RETRIEVE: hybrid search over Qdrant; runs only for SEMANTIC/MULTI/PROFILE
4. SCORE: heuristic reranker orders candidates
5. BUILD_CONTEXT: `ChatService.build_prompt()` assembles the prompt
6. GENERATE: the selected model streams tokens
7. POST_PROCESS: updates memory access stats, extracts new facts (skipped after a cloud error)

SSE contract for `POST /chat` (each event is `data: <json>\n\n`):
- `{"token": "..."}`: one streamed chunk
- `{"searching": true}`: web search started (sent before the search request)
- `{"search_error": "<reason>"}`: the search failed or isn't set up; the reply follows without it
- `{"thinking": true}`: the model started reasoning (sent once; the reasoning itself is never sent)
- `{"cloud_error": true, "error_type": "auth_error|rate_limit|network_error|unknown", "message": "...", "model": "..."}`
- `{"error": "..."}`: any other generation or stream failure
- `{"done": true}`: generation finished

Detail: `app/services/CLAUDE.md` (pipeline, memory) and `static/CLAUDE.md` (frontend).

## Architecture diagrams
`docs/architecture/` holds the C4 model (`workspace.dsl`), sequence diagrams for `/chat` and
the memory lifecycle, and the SQLite ER diagram. `generated/` is produced by
`python scripts/arch_extract.py` and is the ground truth the diagrams are checked against.
- Any change to the pipeline stages, Flask routes, SSE events, SQLAlchemy models or external
  services must update the matching diagram and rerun `scripts/arch_extract.py` in the same PR.

## Design rules
- **Deterministic Python orchestrator; LLMs are tools inside it, not agents.** Local models
  can't reliably coordinate multi-agent pipelines; fixed stages in code can.
- **Minimise LLM calls; prefer explicit heuristics where the logic can be written down**
  (e.g. the reranker). Each local call adds seconds of latency and a non-deterministic
  failure point; heuristics are instant, testable and explainable.
- **Embeddings stay local** (`nomic-embed-text` via Ollama), so Qdrant vectors stay
  compatible when the chat model changes.
- **Structured extraction never goes to the cloud.** `CloudWrapper.generate_json()` and
  `get_embedding()` raise `NotImplementedError` on purpose; do not "fix" this.
  Classification, extraction and embedding always use the local model, so the memory
  pipeline works with no API keys and never depends on a cloud call. Generation with a
  cloud model does send the prompt to that provider.
- **Each pipeline stage fails open** with its own error handling and a recorded fallback,
  so one broken stage degrades the answer instead of blocking it, and the dashboard
  shows which stage failed.
- **Errors are surfaced to the user explicitly, never hidden by automatic fallback.**
  A failed cloud call emits a `cloud_error` event; the app never silently answers with
  a different model, which would hide bad keys, quota limits and the quality drop.
- **Web search results are ephemeral**: used for one prompt, never stored in SQLite or
  Qdrant. Web content is time-sensitive and unverified; persisting it would let stale
  facts resurface as the user's memories.

## Workflow
- One feature branch per feature area; verify it (tests + app check) before merging.
- Hooks live in `.claude/settings.json`:
  - `git_guard`: blocks branch switches, restores, hard resets and forced cleans when there are uncommitted changes
  - `test_guard`: after a `.py` edit, runs the matching `tests/unit/test_<module>.py`
  - `lint_guard`: after a `.py` edit, runs `ruff check` on that file and reports findings; never fixes. If ruff can't run it says so without blocking
  - `stop_guard`: before you finish, runs `tests/unit` if any `.py` files changed
  - `session_brief`: branch, git status and Ollama status at session start
  - The test and lint hooks run in `.venv` (`project_python.py`), falling back to the `python` on PATH
- If a hook blocks you, do not work around it. Tell me what was blocked and ask.
- `.env` is denied to Read/Edit. Never ask for or print API keys.

## File notes
- `static/stlye.css`: the filename typo is real and templates reference it; don't rename casually.
- `app.py.bak`: backup of the original monolithic app; not used.
- `instance/semantic_memory.json`: legacy JSON memory store kept as a backup; not read
  at runtime (`scripts/migrate_json_to_qdrant.py` migrated it to Qdrant).
