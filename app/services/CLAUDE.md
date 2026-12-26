# app/services

Constants are class attributes or live in `config.py`. Read them there; don't copy
values into docs or comments.

## Pipeline context (`orchestrator.py`)
`process_message()` builds one `ctx` dict and passes it through every stage. Key fields:
`classification`, `web_results`, `candidates`, `scored_candidates`, `assembled_prompt`,
`response_text`, `timings`, `errors` (list of `{stage, error, fallback}`), `cloud_failed`.
The last run's ctx is kept as `_last_pipeline_ctx`; `main._record_pipeline_run` turns it
into a dashboard entry, and `get_pipeline_metadata()` exposes it for diagnostics.

| Stage | Runs when | On error |
|---|---|---|
| CLASSIFY | always (fixed SEMANTIC result if `GATEKEEPER_ENABLED` is off) | SEMANTIC, confidence 0 |
| WEB_SEARCH | `search_mode` "on", or "auto" + WEB_SEARCH classification | `search_error` event, recorded in `errors`, continue without results |
| RETRIEVE | memory_need is in `RETRIEVAL_NEEDS` (SEMANTIC, MULTI, PROFILE) and the store is non-empty | empty candidates |
| SCORE | candidates exist; reranker if `RERANKER_ENABLED` | passthrough, unchanged order |
| BUILD_CONTEXT | always | minimal `User: ...\nAssistant:` prompt |
| GENERATE | always | `cloud_error` event (`CloudGenerationError`) or `error` event |
| POST_PROCESS | unless `cloud_failed` | logged, skipped |

- Queries: retrieval and web search use the gatekeeper's `retrieval_keys` joined, or the
  raw message if there are none. The BM25 query is the message plus the keys.
- Every stage records its time in `ctx["timings"]` with `time.perf_counter()`.
- Model routing: `_resolve_llm(name)` looks up `model_registry` and falls back to
  `local_llm` with a warning for unknown names. Only GENERATE uses the selected model;
  classification, embeddings and extraction always use `local_llm`.
- Thinking: `think=` is passed to `generate()` only if the model has `supports_thinking`
  (tags in `config.THINKING_MODELS`). The wrapper calls those models through Ollama's
  `/api/chat`, always with the same `num_ctx` (a change makes Ollama reload the model),
  `keep_alive` set to `config.OLLAMA_KEEP_ALIVE` (a reload is slow and can stall) and
  with thinking off for `generate_json()` and non-streamed calls. When streaming it drops the reasoning and yields `THINKING_STARTED` once, which GENERATE turns into the
  `thinking` event and keeps out of `response_text`.
- POST_PROCESS bumps `access_count`/`last_accessed` on the scored candidates, then (for
  saved conversations) runs `MemoryService.process_semantic_memory()` on the exchange.
  Raw web results are never passed to it.

## Gatekeeper (`gatekeeper.py`)
`MemoryGatekeeper.classify()` calls `local_llm.generate_json()` with the
`memory_classification` prompt and the last `GATEKEEPER_CONTEXT_WINDOW` messages. It
parses JSON leniently (strips code fences, finds the first object); anything invalid
becomes SEMANTIC. For WEB_SEARCH, `retrieval_keys` are meant to be search-engine keywords.

## Web search (`web_search.py`)
`WebSearchService.search()` never raises: it returns `{results, query, result_count, error}`.
`config.WEB_SEARCH_PROVIDER` picks Ollama (default) or Tavily; both return the same result
shape. `is_available` requires `WEB_SEARCH_ENABLED` and that provider's API key
(`OLLAMA_API_KEY` or `TAVILY_API_KEY`); `unavailable_reason` says what is missing. Errors are
worded for the user, who sees them. Truncation limits are `config.WEB_SEARCH_*`. `format_for_prompt()` builds the `[Web Search Results]` block;
the cite-your-sources instruction is added by `ChatService.build_prompt()`.

## Retrieval (`retrieval.py`)
`HybridRetriever.search()` runs Qdrant dense search and BM25 (one after the other) and fuses them
with Reciprocal Rank Fusion (`RRF_K`). Each result has `dense_score`, `sparse_score`, `fused_score`.
- The BM25 index is built lazily on first search, which avoids a Qdrant file-lock clash
  with Flask's debug reloader (two processes). `VectorStore` is lazy for the same reason.
- `add_to_index()` does a full rebuild, because BM25 IDF statistics go stale on append.
  Callers that change the store (`store_facts`, consolidate, prune) must trigger a rebuild.
- Tokenisation is lowercase + whitespace split.

## Reranker (`reranker.py`)
`HeuristicReranker.rerank()` scores each candidate as a weighted sum of retrieval
relevance (min-max-normalised `fused_score`), recency, importance, usage and memory-type
boost. Tunables: `WEIGHTS` (must sum to 1.0), `TYPE_BOOSTS`, `RECENCY_DECAY`, `USAGE_CAP`.
Each result gets `rerank_score` and a `score_breakdown` dict; `explain()` renders it as text.

## Memory lifecycle (`memory_lifecycle.py`)
Background only, never during chat. Scheduled by APScheduler in `main.py` using
`config.LIFECYCLE_*`; manual trigger `POST /memory-lifecycle` with action
decay/consolidate/prune/full.
- Strength measures retention ("worth keeping?") and is separate from the reranker's
  relevance score. Formula weights and thresholds are `MemoryLifecycle` class attributes
  (some read from `config.LIFECYCLE_*` / `CONSOLIDATION_*`).
- Decay: recomputes strength for non-consolidated memories and writes only meaningful changes.
- Consolidate: greedy cosine clustering of weak memories; each large-enough cluster is
  merged by the LLM (`memory_consolidation` prompt) into a new `consolidated`-type memory,
  and the originals are flagged `consolidated: True`. Procedural memories are never consolidated.
- Prune: deletes weak consolidated originals and never-accessed, very weak memories.
  Procedural and high-importance memories are always protected.

## Memory storage (`memory_service.py`, `chat_service.py`)
- Fact id = SHA256 of the normalised text; `VectorStore` converts it to a UUID point id.
- New facts are deduplicated against the nearest existing vector (`SIMILARITY_THRESHOLD`).
- Metadata per memory: `memory_type`, `importance`, `strength`, `access_count`,
  `created_at`, `last_accessed`, `source_conversation_id`, `consolidated`, `message_ids`
  (+ `source_memory_ids` on consolidated memories).
- `ChatService.auto_summarize()` runs from `POST /message` after assistant messages. Once
  enough messages are unsummarized it updates the rolling summary and extracts facts
  from the summarized span.
