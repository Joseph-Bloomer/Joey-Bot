# One chat message: `POST /chat` through the 7 stages

Follows one message from the browser through `ChatOrchestrator.process_message()` to the
end of the SSE stream, then the follow-up requests the browser makes. Generated from commit
`a46bdbe`; arrows are checked against `generated/calls.txt` and the cited lines.

Reading notes:
- SSE events are yielded by the orchestrator and relayed unchanged by `main.chat`'s
  `Response(stream_with_context(...))` (main.py:251-272). Each is `data: <json>\n\n`.
- `"done"` is sent only after a generation that did not raise (orchestrator.py:436). After
  `cloud_error` or `error` there is no `"done"`; the stream just ends.
- POST_PROCESS runs **after** `"done"` but **before** the HTTP stream closes. The browser's
  `done` handler only breaks the inner loop (script.js:185-186), so the browser keeps reading
  until fact extraction has finished and only then re-enables the input.
- Constant names (e.g. `MAX_RECENT_MESSAGES`) are in `config.py` or on the class; values are
  not copied here.

```mermaid
sequenceDiagram
    autonumber
    actor J as Joseph
    participant B as Browser<br/>static/script.js
    participant F as Flask app<br/>main.py
    participant DB as SQLite<br/>instance/joeybot.db
    participant O as ChatOrchestrator
    participant G as MemoryGatekeeper
    participant W as WebSearchService
    participant T as Search API<br/>Ollama or Tavily
    participant R as HybridRetriever
    participant Q as VectorStore + Qdrant
    participant S as HeuristicReranker
    participant C as ChatService
    participant L as OllamaWrapper<br/>to Ollama (local)
    participant X as CloudWrapper<br/>LiteLLM to Gemini
    participant M as MemoryService

    J->>B: types a message, presses Send
    B->>F: POST /chat {message, mode, search_mode, thinking, model, conversation_id, history}
    alt saved chat (conversation_id set)
        F->>DB: Message.query last MAX_RECENT_MESSAGES
        DB-->>F: recent messages
    else unsaved chat
        Note over F: recent_messages = history[-MAX_RECENT_MESSAGES:]
    end
    F->>O: process_message(...) as a generator (response is text/event-stream)

    Note over O,G: Stage 1 CLASSIFY
    alt gatekeeper set and GATEKEEPER_ENABLED
        O->>G: classify(message, last GATEKEEPER_CONTEXT_WINDOW messages)
        G->>L: generate_json(memory_classification prompt)
        L-->>G: JSON text, or None on failure
        G-->>O: {memory_need, retrieval_keys, confidence}, invalid output becomes SEMANTIC
    else gatekeeper disabled
        Note over O: fixed SEMANTIC, confidence 0
    end
    Note right of O: exception: SEMANTIC, error recorded for the dashboard

    Note over O,T: Stage 2 WEB_SEARCH
    alt search_mode "off", or "auto" and memory_need is not WEB_SEARCH
        Note over O: skipped, web_results stays None
    else search_mode "on", or "auto" and memory_need is WEB_SEARCH
        alt is_available (WEB_SEARCH_ENABLED and the key for WEB_SEARCH_PROVIDER)
            O-)B: SSE {"searching": true}
            B->>B: showStatusIndicator("Searching the web…")
            O->>W: search(retrieval_keys joined, or the raw message)
            W->>T: POST ollama.com/api/web_search or api.tavily.com/search (WEB_SEARCH_TIMEOUT)
            T-->>W: results
            W-->>O: {results, query, result_count, error}, never raises
        else not available
            Note over O: no request is made
        end
        opt search failed or not available
            O-)B: SSE {"search_error": reason}, error recorded for the dashboard
            B->>B: showSearchError(reason) above the reply
        end
    end

    Note over O,Q: Stage 3 RETRIEVE
    alt memory_need is SEMANTIC, MULTI or PROFILE
        O->>Q: store.count()
        alt store is empty
            Note over O: 0 candidates
        else store has memories
            O->>L: get_embedding(query), always the local model
            L-->>O: vector, or None (then 0 candidates)
            O->>R: search(message + keys for BM25, embedding, SEMANTIC_RESULTS_COUNT)
            opt first search since start-up
                R->>Q: get_all() to build the BM25 index
            end
            R->>Q: count(), search(embedding) dense
            Note over R: BM25 scores (rank_bm25), then RRF fusion
            R-->>O: candidates with dense, sparse and fused scores
        end
    else NONE, RECENT or WEB_SEARCH
        Note over O: skipped, no candidates
    end

    Note over O,S: Stage 4 SCORE
    opt candidates exist
        alt reranker set and RERANKER_ENABLED
            O->>S: rerank(candidates, top_k=SEMANTIC_RESULTS_COUNT)
            S-->>O: scored candidates (exception: passthrough)
        else reranker disabled
            Note over O: passthrough, order unchanged
        end
    end

    Note over O,C: Stage 5 BUILD_CONTEXT
    O->>C: get_user_profile_context()
    C->>DB: UserProfile.query.first()
    opt saved chat
        O->>DB: Conversation.query.get(id), read rolling_summary
    end
    opt web_results present
        O->>W: format_for_prompt(web_results)
    end
    O->>C: build_prompt(mode prefix, profile, memories, summary, history, turn, web context)
    C-->>O: assembled prompt (exception: minimal "User: ... Assistant:" prompt)

    Note over O,X: Stage 6 GENERATE, model from _resolve_llm(model), unknown name falls back to local
    alt local model (CHAT_MODEL or EXTRA_LOCAL_MODELS)
        O->>L: generate(prompt, stream=True), plus think=true/false if supports_thinking
        opt thinking on and the model starts reasoning
            L-->>O: THINKING_STARTED, the reasoning itself is dropped
            O-)B: SSE {"thinking": true}
            B->>B: showStatusIndicator("Thinking…")
        end
        loop each chunk
            L-->>O: token
            O-)B: SSE {"token": "..."}
            B->>B: removeStatusIndicator(), appendToStreamingMessage()
        end
        Note over L,O: an Ollama failure does not raise: it arrives as a token "[Error: ...]"
        O-)B: SSE {"done": true}
    else cloud model, stream succeeds
        O->>X: generate(prompt, stream=True)
        loop each chunk
            X-->>O: token
            O-)B: SSE {"token": "..."}
        end
        O-)B: SSE {"done": true}
    else cloud model raises CloudGenerationError (tokens may already have streamed)
        X-->>O: CloudGenerationError(auth_error, rate_limit, network_error or unknown)
        Note over O: ctx.cloud_failed = true, error recorded
        O-)B: SSE {"cloud_error": true, "error_type", "message", "model"}
        B->>B: showCloudErrorFallback(), no automatic switch to the local model
    else any other exception
        O-)B: SSE {"error": "..."}
        B->>B: updateStreamingMessage(..., isError)
    end

    Note over O,M: Stage 7 POST_PROCESS
    alt ctx.cloud_failed
        Note over O: skipped entirely, no access updates, no fact extraction
    else no cloud failure
        loop each scored candidate
            O->>Q: get_memory(id), update_metadata(access_count + 1, last_accessed)
        end
        opt saved chat and response_text not empty
            O->>M: process_semantic_memory(id, "User: ... Assistant: ...", [])
            M->>L: generate_json(fact_extraction prompt)
            loop each extracted fact
                M->>L: get_embedding(fact)
                M->>Q: count(), search(n_results=1), duplicate if above SIMILARITY_THRESHOLD
                M->>Q: add_memory(sha256 id, text, vector, metadata)
            end
            opt at least one fact stored
                M->>R: add_to_index(), full BM25 rebuild from get_all()
            end
        end
    end
    O-->>F: generator ends, ctx kept as _last_pipeline_ctx
    F->>F: _record_pipeline_run() in finally, adds a dashboard entry
    F--)B: HTTP stream closes

    Note over B,F: After the stream closes (script.js:192-221)
    B->>B: push user and assistant turns to conversationHistory
    opt saved chat
        B->>F: POST /message {role: "user"}
        B->>F: POST /message {role: "assistant"}
        F->>C: auto_summarize(id), assistant messages only
        B->>F: GET /conversations, GET /memory-stats/id
    end
    opt at least one token counted
        B->>F: POST /token-usage {model_name, tokens_output, tokens_per_second, duration_ms}
    end
```

Not shown: a non-cloud exception that escapes `process_message` itself (outside a stage's own
handler) is caught in `main.chat` and sent as `{"error": ...}` (main.py:262-265).
