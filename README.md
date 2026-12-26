# Joey-Bot
A Flask chatbot with long-term memory, running locally on Gemma 3 4B via Ollama.
Optional extras: Gemini 3.5 Flash as a cloud model and Tavily web search.

## Features
- **Local first:** chat runs on `gemma3:4b`; embeddings, memory classification and fact
  extraction always stay local (`nomic-embed-text`), so the app works with no API keys.
- **Three-tier memory:** recent messages, semantic memories in a local Qdrant store
  (hybrid dense + BM25 search), and a rolling per-conversation summary. Memories decay,
  consolidate and are pruned in the background.
- **Extra local model:** Gemma 4 E4B (`gemma4:e4b`) is also in the model dropdown for chat.
  Classification, memory extraction and embeddings still use Gemma 3 4B. Add more in
  `EXTRA_LOCAL_MODELS` in `config.py`.
- **Optional cloud model:** pick Gemini 3.5 Flash from the model dropdown when
  `GEMINI_API_KEY` is set. Errors are shown explicitly, never hidden by a silent fallback.
- **Optional web search:** Off / Auto / On toggle, using Tavily when `TAVILY_API_KEY` is set.
  Results are used for one answer only and never stored.
- **Pipeline dashboard:** `/dashboard` shows each message's 7-stage run (classify,
  web search, retrieve, score, build context, generate, post-process).

## Setup
1. Install [Ollama](https://ollama.com) and start it: `ollama serve`
2. Pull the models:
   ```bash
   ollama pull gemma3:4b
   ollama pull nomic-embed-text
   ollama pull gemma4:e4b        # optional: Gemma 4 E4B chat option
   ```
3. Create a virtual environment, activate it and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1    # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   If PowerShell blocks the activation script, use `.\.venv\Scripts\python.exe` in place of
   `python` in the commands here (and `.\.venv\Scripts\python.exe -m pip` for `pip`).
4. Optional: copy `.env.example` to `.env` and add `GEMINI_API_KEY` and/or `TAVILY_API_KEY`.
5. With the virtual environment active (activate it in each new terminal), run the app and
   open http://localhost:5000:
   ```bash
   python main.py
   ```
   `ModuleNotFoundError: No module named 'flask'` means the virtual environment isn't active.
   `instance/joeybot.db` (SQLite) and `instance/vectordb/` (Qdrant) are created on first run.

## Tests
Run these with the virtual environment active:
```bash
python -m pytest tests/unit -q              # unit tests, no Ollama needed
python -m pytest tests/test_gatekeeper.py   # live tests, need Ollama + gemma3:4b
pip install -r requirements-dev.txt         # dev tools (ruff)
python -m ruff check .
```

## Project structure
- `main.py`: Flask routes and service wiring
- `config.py`: settings and thresholds
- `app/models/`: Ollama and cloud model wrappers
- `app/services/`: the chat pipeline (orchestrator, gatekeeper, retrieval, reranker, memory, web search)
- `app/data/`: SQLite models and the Qdrant wrapper
- `app/prompts/`: LLM prompt templates
- `static/`, `templates/`: chat UI and dashboard
- `scripts/migrate_json_to_qdrant.py`: one-off migration from the old JSON memory store
- `tests/`: unit tests (`tests/unit/`) and live gatekeeper tests
- `instance/`: local data; the database, vector store and legacy JSON file are git-ignored
