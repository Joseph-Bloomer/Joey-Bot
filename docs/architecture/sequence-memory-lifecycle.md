# Memory lifecycle: scheduled decay, consolidation and pruning

How semantic memories age. APScheduler runs three **independent** interval jobs; there is no
single scheduled "full" run. `run_full_cycle()` (decay, then consolidate, then prune) is only
reached through the manual `POST /memory-lifecycle {"action": "full"}` from the dashboard.
Generated from commit `a46bdbe`; arrows are checked against `generated/calls.txt` and the
cited lines.

- Scheduler set-up: main.py:196-217, started at import time when `LIFECYCLE_ENABLED`.
  Each job runs `_run_lifecycle_task()` inside `app.app_context()` and logs any exception
  (main.py:186-194).
- The lifecycle never runs during a chat request. It uses the local model only, through
  `memory_service.llm` (memory_lifecycle.py:295, :305).
- Thresholds and weights are `MemoryLifecycle` class attributes or `config.LIFECYCLE_*` /
  `CONSOLIDATION_*`. Values are not copied here.

```mermaid
sequenceDiagram
    autonumber
    participant AP as APScheduler<br/>BackgroundScheduler
    participant D as Dashboard<br/>static/dashboard.js
    participant F as Flask app<br/>main.py
    participant LC as MemoryLifecycle
    participant MS as MemoryService
    participant L as OllamaWrapper<br/>to Ollama (local)
    participant VS as VectorStore
    participant Q as Qdrant<br/>instance/vectordb
    participant R as HybridRetriever<br/>BM25 index

    Note over AP,F: Triggers
    alt scheduled job (one of three intervals)
        AP->>F: _run_lifecycle_task(name, fn) in app context
        Note right of AP: decay every LIFECYCLE_DECAY_HOURS, consolidate every LIFECYCLE_CONSOLIDATE_HOURS, prune every LIFECYCLE_PRUNE_DAYS
    else manual trigger
        D->>F: POST /memory-lifecycle {action: decay, consolidate, prune or full}
        Note right of D: full = run_full_cycle(): decay, consolidate, prune in order, with no try, so a failure stops the later steps and the route returns 500
    end

    rect rgba(200, 220, 255, 0.25)
    Note over LC,Q: decay_all_strengths()
    F->>LC: decay_all_strengths()
    LC->>Q: store.client.scroll(with_vectors=False), paged, bypassing VectorStore methods
    Q-->>LC: all points (id, text, payload)
    loop each memory not flagged consolidated
        LC->>LC: calculate_strength(metadata) from recency, access count and importance (STRENGTH_WEIGHTS)
        opt strength changed meaningfully
            LC->>Q: store.client.set_payload({strength})
        end
    end
    LC->>LC: set _last_lifecycle_run
    LC-->>F: {total_processed, updated, strong_count, medium_count, weak_count, elapsed_ms}
    end

    rect rgba(200, 255, 200, 0.25)
    Note over LC,R: consolidate()
    F->>LC: consolidate()
    LC->>Q: store.client.scroll(with_vectors=True)
    LC->>LC: keep weak memories (below CONSOLIDATION_STRENGTH_THRESHOLD, not consolidated, not procedural)
    alt no weak memories
        LC-->>F: zero counts, _last_lifecycle_run not updated
    else some weak memories
        LC->>LC: _greedy_cluster() by cosine similarity (CONSOLIDATION_SIMILARITY_THRESHOLD, CONSOLIDATION_MIN_CLUSTER_SIZE)
        loop each cluster, exceptions caught per cluster
            LC->>MS: prompts["memory_consolidation"]
            LC->>L: memory_service.llm.generate(prompt, stream=False)
            L-->>LC: merged text (empty or too short: cluster skipped)
            LC->>L: memory_service.llm.get_embedding(merged text)
            LC->>MS: compute_fact_hash(merged text)
            LC->>VS: add_memory(memory_type "consolidated", source_memory_ids)
            VS->>Q: upsert
            loop each original in the cluster
                LC->>VS: set_payload_by_point_id({consolidated: true})
                VS->>Q: set_payload
            end
            LC->>R: build_bm25_index(), once per merged cluster
            R->>VS: get_all()
        end
        LC->>LC: set _last_lifecycle_run
        LC-->>F: {clusters_found, memories_consolidated, orphan_weak_memories, elapsed_ms}
    end
    end

    rect rgba(255, 220, 200, 0.25)
    Note over LC,R: prune()
    F->>LC: prune()
    LC->>Q: store.client.scroll(with_vectors=False)
    loop each memory
        alt procedural, or importance at least PRUNE_IMPORTANCE_PROTECT
            Note over LC: protected
        else consolidated and strength below PRUNE_CONSOLIDATED_STRENGTH
            Note over LC: marked for deletion
        else never accessed and strength below PRUNE_UNUSED_STRENGTH
            Note over LC: marked for deletion
        end
    end
    loop each marked memory, VectorStoreError caught per item
        LC->>VS: delete_by_point_id(id)
        VS->>Q: delete
    end
    opt anything was marked
        LC->>R: build_bm25_index()
        R->>VS: get_all()
    end
    LC->>LC: set _last_lifecycle_run
    LC-->>F: {pruned_consolidated, pruned_unused, protected_count, elapsed_ms}
    end

    alt scheduled job
        F->>F: log result, or log the exception as a warning
    else manual trigger
        F-->>D: 200 {action, result}, or 500 {error}
        D->>F: GET /semantic-memory-stats (refresh)
    end
```

Notes from the code:
- `decay_all_strengths()` and `_scroll_all_memories()` call `store.client` (the raw
  `QdrantClient`) directly instead of `VectorStore` methods (memory_lifecycle.py:139, :463).
- Prune counts are incremented when a memory is marked, before the delete is attempted
  (memory_lifecycle.py:393-402), so a failed delete is still counted.
- `/semantic-memory-stats` reports `last_lifecycle_run` from a module-level global
  (memory_lifecycle.py:19-23); it resets on restart.
