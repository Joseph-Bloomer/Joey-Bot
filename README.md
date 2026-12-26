# Joey-Bot
A Flask chatbot with long-term memory, running locally on Gemma 4 E4B via Ollama.
Optional extras: Gemini 3.5 Flash as a cloud model and web search.

## Features
- **Local first:** chat runs on `huihui_ai/gemma-4-abliterated:e4b`; embeddings, memory classification and fact
  extraction always stay local (`nomic-embed-text`), so the app works with no API keys.
- **Three-tier memory:** recent messages, semantic memories in a local Qdrant store
  (hybrid dense + BM25 search), and a rolling per-conversation summary. Memories decay,
  consolidate and are pruned in the background.
- **Local models:** Gemma 4 E4B (9.6 GB download) is the default. It also classifies every
  message, extracts memories and writes summaries. Other models can be picked in the dropdown
  for chat replies: Anything-3 9B, DeepSeek V4.1 Flash 9B and Qwen 3.8 27B. All have a Thinking
  on/off toggle. Replies from a non-default model are slower if both can't fit in GPU memory,
  because Ollama reloads them on every message. Qwen needs about 17 GB of memory and is slow
  without a dedicated GPU. Models are set in `config.py` (`CHAT_MODEL`, `EXTRA_LOCAL_MODELS`, `THINKING_MODELS`).
- **Optional cloud model:** pick Gemini 3.5 Flash from the model dropdown when
  `GEMINI_API_KEY` is set. Errors are shown explicitly, never hidden by a silent fallback.
- **Optional web search:** Off / Auto / On toggle, using Ollama web search when
  `OLLAMA_API_KEY` is set (the account needs usage credits or a plan), or Tavily with
  `WEB_SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY`. Results are used for one answer only and
  never stored. If a search fails, the chat says why.
- **Pipeline dashboard:** `/dashboard` shows each message's 7-stage run (classify,
  web search, retrieve, score, build context, generate, post-process).

## Setup
1. Install [Ollama](https://ollama.com) and start it: `ollama serve`
2. Pull the models:
   ```bash
   ollama pull huihui_ai/gemma-4-abliterated:e4b   # 9.6 GB, the default
   ollama pull nomic-embed-text
   # optional, for the model dropdown:
   ollama pull iamherebefore/anything-3:9b              # 5.7 GB
   ollama pull eriktonon/deepseek-v4.1-flash-1017:9b    # 5.6 GB
   ollama pull huihui_ai/Qwen3.8-abliterated            # 17 GB
   ```
3. Create a virtual environment, activate it and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1    # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   If PowerShell blocks the activation script, use `.\.venv\Scripts\python.exe` in place of
   `python` in the commands here (and `.\.venv\Scripts\python.exe -m pip` for `pip`).
4. Optional: copy `.env.example` to `.env` and add `OLLAMA_API_KEY` (web search)
   and/or `GEMINI_API_KEY`.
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
python -m pytest tests/test_gatekeeper.py   # live tests, need Ollama + CHAT_MODEL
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
