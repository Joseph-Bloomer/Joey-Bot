# Joey-Bot architecture diagrams

Generated on **2026-12-05** from commit **`a46bdbe235b53cb75fca20140924e7cf6b568691`**
(`main`, "Feat/gemma4 local option (#5)"). If the code has moved on since then, regenerate
`generated/` and re-check the diagrams against it.

## Diagrams

| File | Question it answers |
|---|---|
| [`workspace.dsl`](workspace.dsl), System Context view | Who uses Joey-Bot, and which outside services (Gemini, Ollama web search, Tavily) does it call? |
| [`workspace.dsl`](workspace.dsl), Container view | Which processes and stores make up Joey-Bot (browser, Flask, SQLite, Qdrant, Ollama, scheduler), and how do they talk? |
| [`workspace.dsl`](workspace.dsl), Component view | Which service inside the Flask app calls which, and which one touches each external system? |
| [`sequence-chat.md`](sequence-chat.md) | What happens, stage by stage, when one message is sent to `POST /chat`, and when is each SSE event sent? |
| [`sequence-memory-lifecycle.md`](sequence-memory-lifecycle.md) | How do the scheduled decay, consolidation and pruning jobs change stored memories? |
| [`er-sqlite.md`](er-sqlite.md) | What tables are in `instance/joeybot.db`, and what is kept in Qdrant instead? |

## Generated facts (`generated/`)

Produced by tools that read the code, with no LLM involved. These are the ground truth the
diagrams were checked against.

| File | Content | Tool |
|---|---|---|
| `imports.txt`, `imports.svg` | Module import graph of `app/`, `main.py`, `config.py`, `utils/` | `scripts/arch_extract.py` (ast) |
| `pydeps-imports.txt` | The same graph from pydeps, as a cross-check (identical edges) | pydeps 3.0.9 |
| `calls.txt` | Function-level call graph for `app/services/` and `main.py`, with call sites | `scripts/arch_extract.py` (ast) |
| `calls.svg` | `calls.txt` rolled up to class or module level | `scripts/arch_extract.py` |
| `pyan-calls.txt` | pyan3's call graph, as a baseline | pyan3 2.9.0 |
| `externals.txt` | Every call into SQLite, Qdrant, LiteLLM, requests (Ollama, Ollama web search and Tavily), APScheduler, rank_bm25 | `scripts/arch_extract.py` |
| `routes.txt` | Flask routes in `main.py` and what each handler calls | `scripts/arch_extract.py` |

pyan3 cannot resolve calls on injected objects (`self.gatekeeper.classify()`,
`self.memory_service.store.count()`), so it misses most of the orchestrator's edges.
`arch_extract.py` infers those attribute types from `__init__`, parameter annotations and the
constructor calls in `main.py`. Anything it cannot type is listed as `UNRESOLVED` rather than
guessed; at this commit there are none. Graphviz is not needed: the SVGs are drawn by
the script itself.

Regenerate (pyan3 and pydeps are optional and only feed the two cross-check files):

    python scripts/arch_extract.py
    # optional cross-checks, from any environment with pyan3 and pydeps installed:
    pyan3 app/services/*.py main.py --uses --no-defines --dot > pyan.dot
    pydeps main.py --show-deps --no-output --max-bacon 0 > pydeps.json
    python scripts/arch_extract.py --pyan-dot pyan.dot --pydeps-json pydeps.json

## How to view

- **`workspace.dsl`**: paste it into the [Structurizr playground](https://playground.structurizr.com),
  or run Structurizr Lite locally from this folder
  (`docker run -it --rm -p 8080:8080 -v "$PWD:/usr/local/structurizr" structurizr/lite`)
  and open http://localhost:8080.
- **`.md` files**: GitHub renders the `mermaid` code blocks directly. Elsewhere, paste the
  block into [mermaid.live](https://mermaid.live).
- **`generated/*.svg`**: open in any browser.

## Conventions

- Every relationship and arrow cites, or was checked against, a line in `generated/` or the
  source. Anything that could not be confirmed carries a `(?)` marker instead of being drawn
  as fact.
- Constant names from `config.py` and class attributes are used, never their values, so the
  diagrams don't go stale when a threshold changes.
