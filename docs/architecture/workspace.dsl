/*
 * Joey-Bot architecture (C4): System Context, Container and Component views.
 * Generated from commit a46bdbe; every relationship was checked against
 * docs/architecture/generated/ (calls.txt, externals.txt, routes.txt) or the cited source line.
 * Descriptions ending in "(?)" could not be confirmed from this repository's code.
 * View: https://playground.structurizr.com (paste this file) or Structurizr Lite.
 */
workspace "Joey-Bot" "Local-first Flask chatbot with three-tier memory and a deterministic 7-stage pipeline." {

    !identifiers flat

    model {
        joseph = person "Joseph" "Single user. Chats in the browser and watches pipeline runs on /dashboard."

        gemini = softwareSystem "Gemini API (via LiteLLM)" "Google Gemini cloud models. Only registered when GEMINI_API_KEY is set (main.py:58-69)." "External"
        ollamaSearch = softwareSystem "Ollama web search" "Hosted web search API, ollama.com/api/web_search. Default WEB_SEARCH_PROVIDER (app/services/web_search.py)." "External"
        tavily = softwareSystem "Tavily" "Web search API, api.tavily.com/search. Used when WEB_SEARCH_PROVIDER=tavily (app/services/web_search.py)." "External"

        joeybot = softwareSystem "Joey-Bot" "Chatbot with recent-message, semantic (Qdrant) and rolling-summary memory." {

            browser = container "Browser UI" "Chat page (templates/index.html + static/script.js) and pipeline dashboard (templates/dashboard.html + static/dashboard.js). Vanilla JS, no build step." "HTML, vanilla JS" "Browser"

            flaskApp = container "Flask app" "Routes, service wiring and model registry (main.py). Runs the 7-stage ChatOrchestrator for every message; keeps dashboard run history in memory." "Python, Flask" {
                routes = component "Routes and wiring" "Flask route handlers, model registry, _record_pipeline_run (main.py)." "Flask"
                orchestrator = component "ChatOrchestrator" "Deterministic 7-stage pipeline; each stage fails open and records (stage, error, fallback) (app/services/orchestrator.py)." "Python"
                gatekeeper = component "MemoryGatekeeper" "CLASSIFY: labels memory need NONE/RECENT/SEMANTIC/PROFILE/MULTI/WEB_SEARCH (app/services/gatekeeper.py)." "Python + local LLM"
                webSearch = component "WebSearchService" "WEB_SEARCH: Ollama or Tavily search; never raises; results used for one prompt only (app/services/web_search.py)." "Python, requests"
                retrieval = component "HybridRetriever" "RETRIEVE: dense Qdrant search + in-memory BM25, fused with RRF (app/services/retrieval.py)." "Python, rank_bm25"
                reranker = component "HeuristicReranker" "SCORE: weighted heuristic scoring, no LLM (app/services/reranker.py)." "Python"
                chatService = component "ChatService" "BUILD_CONTEXT prompt assembly, rolling summaries, saving chats (app/services/chat_service.py)." "Python"
                memoryService = component "MemoryService" "Fact extraction, dedup, vector-store writes; owns VectorStore and HybridRetriever (app/services/memory_service.py)." "Python"
                memoryLifecycle = component "MemoryLifecycle" "Decay, consolidation and pruning of semantic memories (app/services/memory_lifecycle.py)." "Python, numpy"
                modelWrappers = component "Model wrappers" "OllamaWrapper (generate, generate_json, get_embedding) and CloudWrapper (generate only; raises CloudGenerationError) (app/models/)." "Python, LiteLLM"
                dataLayer = component "Data layer" "SQLAlchemy models (app/data/database.py) and the Qdrant wrapper VectorStore (app/data/vector_store.py)." "Flask-SQLAlchemy, qdrant-client"
            }

            scheduler = container "APScheduler lifecycle jobs" "BackgroundScheduler started in main.py when LIFECYCLE_ENABLED: three interval jobs (decay, consolidate, prune). Runs in a thread inside the Flask process (main.py:198-213)." "APScheduler" "Job"

            sqlite = container "SQLite" "instance/joeybot.db: conversations, messages, user profile, token usage (app/data/database.py)." "SQLite" "Database"
            qdrant = container "Qdrant" "instance/vectordb/: semantic memories, collection QDRANT_COLLECTION_NAME, cosine distance. Local (embedded) mode inside the Flask process, no server (app/data/vector_store.py:36)." "qdrant-client, local mode" "Database"
            ollama = container "Ollama" "Local model server on localhost:11434: Qwen 3.8 27B as CHAT_MODEL (chat, classification, extraction, summaries), nomic-embed-text (embeddings), plus EXTRA_LOCAL_MODELS for chat." "Ollama" "Model"
        }

        # ---------------- System context ----------------
        joseph -> joeybot "Chats, picks a model and search mode, saves conversations"
        joeybot -> gemini "Sends the assembled prompt and streams tokens back when a Gemini model is selected" "HTTPS via LiteLLM completion(stream=True)"
        joeybot -> ollamaSearch "Searches the web when search_mode is on, or auto + WEB_SEARCH classification" "HTTPS POST, JSON"
        joeybot -> tavily "The same searches, when WEB_SEARCH_PROVIDER=tavily" "HTTPS POST, JSON"

        # ---------------- Containers ----------------
        joseph -> browser "Uses" "Web browser"
        browser -> flaskApp "Sends a message and reads the token stream" "HTTP POST /chat, SSE (text/event-stream)"
        browser -> flaskApp "Loads and saves conversations, messages, profile, token usage; dashboard polls run history every 5 s; triggers lifecycle actions" "HTTP, JSON (fetch)"
        flaskApp -> sqlite "Reads and writes conversations, messages, profile, token usage" "SQLAlchemy"
        flaskApp -> qdrant "Stores, searches, updates and deletes memory vectors and payloads" "qdrant-client (in-process)"
        flaskApp -> ollama "Generates chat, classification, extraction, summaries; computes embeddings" "HTTP via LiteLLM completion()/embedding(), or /api/chat directly for THINKING_MODELS; localhost:11434"
        flaskApp -> gemini "Streams chat tokens for the selected cloud model; errors become cloud_error events" "HTTPS via LiteLLM"
        flaskApp -> ollamaSearch "Web search for one prompt; results never stored" "HTTPS POST via requests"
        flaskApp -> tavily "Web search for one prompt, when selected; results never stored" "HTTPS POST via requests"
        scheduler -> flaskApp "Runs decay / consolidate / prune on their intervals, inside the app context" "In-process thread"

        # ---------------- Components ----------------
        browser -> routes "POST /chat; GET/POST/DELETE conversation, message, profile, usage and dashboard endpoints" "HTTP, SSE + JSON"
        scheduler -> memoryLifecycle "decay_all_strengths() every LIFECYCLE_DECAY_HOURS, consolidate() every LIFECYCLE_CONSOLIDATE_HOURS, prune() every LIFECYCLE_PRUNE_DAYS" "APScheduler interval jobs"

        routes -> orchestrator "Runs process_message() per POST /chat and relays its SSE strings" "Python generator"
        routes -> chatService "save_chat_with_metadata() (POST /save-chat); auto_summarize() after assistant messages (POST /message)" "Python call"
        routes -> memoryService "get_stats() and store.get_all() for /semantic-memory-stats" "Python call"
        routes -> memoryLifecycle "Manual decay / consolidate / prune / full (POST /memory-lifecycle)" "Python call"
        routes -> modelWrappers "Lists and switches local models (GET /models, POST /models/switch; not called by the UI)" "Python call"
        routes -> dataLayer "Loads recent messages for /chat; CRUD for conversations, messages, profile, token usage" "SQLAlchemy"

        orchestrator -> gatekeeper "CLASSIFY: classify(message, recent messages)" "Python call"
        orchestrator -> webSearch "WEB_SEARCH: search(query); BUILD_CONTEXT: format_for_prompt()" "Python call"
        orchestrator -> retrieval "RETRIEVE (SEMANTIC/MULTI/PROFILE only): search(bm25 query, embedding)" "Python call"
        orchestrator -> reranker "SCORE: rerank(candidates) when RERANKER_ENABLED" "Python call"
        orchestrator -> chatService "BUILD_CONTEXT: get_user_profile_context(), build_prompt()" "Python call"
        orchestrator -> memoryService "POST_PROCESS: process_semantic_memory() for saved conversations" "Python call"
        orchestrator -> modelWrappers "RETRIEVE: get_embedding() on the local model; GENERATE: generate(stream=True) on the selected model" "Python call"
        orchestrator -> dataLayer "store.count(); Conversation.rolling_summary; POST_PROCESS store.get_memory()/update_metadata()" "Python call, SQLAlchemy"

        gatekeeper -> modelWrappers "generate_json(memory_classification prompt), always the local model" "Python call"
        webSearch -> ollamaSearch "POST ollama.com/api/web_search with query, max results" "HTTPS via requests"
        webSearch -> tavily "POST api.tavily.com/search with query, depth, max results" "HTTPS via requests"
        retrieval -> dataLayer "store.count()/search() for dense results; store.get_all() to build the BM25 corpus" "Python call"
        chatService -> modelWrappers "generate() for rolling summaries; generate_json() for title + summary (local model)" "Python call"
        chatService -> memoryService "process_semantic_memory() on the newly summarised span" "Python call"
        chatService -> dataLayer "Conversation, Message, UserProfile reads and writes; rollback on summary failure" "SQLAlchemy"
        memoryService -> modelWrappers "generate_json() fact extraction; get_embedding() per fact (local model)" "Python call"
        memoryService -> dataLayer "VectorStore add_memory(), search() for dedup, count(), get_all()" "Python call"
        memoryService -> retrieval "add_to_index(): full BM25 rebuild after new facts" "Python call"
        memoryLifecycle -> memoryService "Uses its llm, prompts and compute_fact_hash()" "Python attribute access"
        memoryLifecycle -> modelWrappers "generate() merges a cluster; get_embedding() of the merged text (local model, via memory_service.llm)" "Python call"
        memoryLifecycle -> retrieval "build_bm25_index() after each merged cluster and after pruning" "Python call"
        memoryLifecycle -> dataLayer "add_memory(), set_payload_by_point_id(), delete_by_point_id()" "Python call"
        memoryLifecycle -> qdrant "scroll() and set_payload() directly on store.client, bypassing VectorStore methods" "qdrant-client"
        modelWrappers -> ollama "completion()/embedding() through LiteLLM; POST /api/chat (THINKING_MODELS), GET /api/tags and POST /api/generate (unload) directly" "HTTP"
        modelWrappers -> gemini "completion(stream=True) through LiteLLM with the provider key; exact endpoint chosen inside LiteLLM (?)" "HTTPS"
        dataLayer -> sqlite "db.Model classes, db.session; create_all() + one ALTER TABLE migration at start-up" "Flask-SQLAlchemy"
        dataLayer -> qdrant "upsert, query_points, retrieve, set_payload, delete, scroll, count" "qdrant-client, local mode"
    }

    views {
        systemContext joeybot "SystemContext" "Who uses Joey-Bot and which outside services it calls." {
            include *
            autoLayout lr
        }

        container joeybot "Containers" "Processes and stores inside Joey-Bot." {
            include *
            autoLayout lr
        }

        component flaskApp "Components" "Services inside the Flask app and what they call." {
            include *
            autoLayout tb
        }

        styles {
            element "Person" {
                shape person
                background #08427b
                color #ffffff
            }
            element "Software System" {
                background #1168bd
                color #ffffff
            }
            element "External" {
                background #999999
                color #ffffff
            }
            element "Container" {
                background #438dd5
                color #ffffff
            }
            element "Component" {
                background #85bbf0
                color #000000
            }
            element "Database" {
                shape cylinder
            }
            element "Browser" {
                shape webbrowser
            }
            element "Job" {
                shape hexagon
            }
            element "Model" {
                shape robot
            }
        }
    }
}
