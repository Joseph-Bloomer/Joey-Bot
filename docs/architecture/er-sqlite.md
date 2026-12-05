# SQLite data model (`instance/joeybot.db`)

Built from the SQLAlchemy models in `app/data/database.py` at commit `a46bdbe`. Table names
are Flask-SQLAlchemy's defaults (class name in snake_case). Column types are shown as
SQLAlchemy types; lengths are in the comments.

```mermaid
erDiagram
    conversation ||--o{ message : "messages (cascade all, delete-orphan)"
    conversation ||--o{ memory_marker : "memory_markers (cascade all, delete-orphan)"
    conversation |o--o{ token_usage : "conversation_id FK only, no ORM relationship"

    conversation {
        Integer id PK
        String title "len 100, not null"
        Text summary "nullable, set by POST /save-chat"
        DateTime created_at "default utcnow"
        DateTime last_updated "default utcnow, onupdate utcnow"
        Text rolling_summary "default empty, ChatService.auto_summarize"
        Integer messages_summarized "default 0"
        DateTime last_summary_at "nullable"
    }
    message {
        Integer id PK
        Integer conversation_id FK "nullable, indexed"
        String role "len 20, user or assistant"
        Text content "not null"
        DateTime timestamp "default utcnow, indexed"
    }
    memory_marker {
        Integer id PK
        Integer conversation_id FK "not null"
        Text summary_text "not null"
        DateTime covers_before "not null"
        DateTime created_at "default utcnow"
        Integer messages_compressed "default 0"
        Integer tokens_saved "default 0"
    }
    token_usage {
        Integer id PK
        Integer conversation_id FK "nullable, not indexed"
        String model_name "len 100, added by start-up migration"
        Integer tokens_output "default 0"
        Float tokens_per_second "default 0"
        Integer duration_ms "default 0"
        DateTime timestamp "default utcnow"
    }
    user_profile {
        Integer id PK
        String name "len 100, default empty"
        Text details "default empty"
        DateTime updated_at "default utcnow"
    }
    thread_view {
        String thread_id PK "len 36"
        String user_id "len 100, not null"
        JSON content "nullable"
        DateTime updated_at "default utcnow"
    }
```

Notes from the code:
- `memory_marker` and `thread_view` are created by `db.create_all()` but nothing in `app/`,
  `main.py`, `static/` or `scripts/` reads or writes them. The rolling summary lives on
  `conversation` instead.
- `user_profile` is used as a single row (`UserProfile.query.first()`, main.py:311, :321).
- `token_usage.model_name` is added by `_migrate_token_usage_model_name()` with a raw
  `ALTER TABLE` if an older database lacks it (database.py:73-83). There is no Alembic.
- Deleting a conversation cascades to its messages and memory markers through the ORM.
  `token_usage` rows keep their `conversation_id`, because there is no relationship or cascade.

## What lives in Qdrant instead (`instance/vectordb/`)

Semantic memories are not in SQLite. They are points in one Qdrant collection
(`config.QDRANT_COLLECTION_NAME`, cosine distance, `QDRANT_VECTOR_SIZE` dimensions from
`nomic-embed-text`), opened in local mode by `VectorStore` (app/data/vector_store.py:36-44).

| Part of the point | Content | Source |
|---|---|---|
| id | UUID made from the first 32 hex characters of the fact's SHA256 | vector_store.py:57-60, memory_service.py:58-62 |
| vector | `nomic-embed-text` embedding of the fact, always computed locally | memory_service.py:132 |
| payload `text`, `original_id` | fact text and the full SHA256 id | vector_store.py:71 |
| payload metadata | `memory_type`, `importance`, `strength`, `access_count`, `created_at`, `last_accessed`, `source_conversation_id`, `consolidated`, `message_ids` | memory_service.py:64-82 |
| extra on merged memories | `memory_type: "consolidated"`, `source_memory_ids` | memory_lifecycle.py:316-327 |

Links back to SQLite are loose: `source_conversation_id` and `message_ids` are stored as strings
in the payload, with no foreign key. Deleting a conversation does not delete its memories.

New facts are always written with `memory_type: "semantic"` and the default importance
(memory_service.py:73). Nothing currently writes `procedural` or `preference`, so the
lifecycle's procedural protection and the reranker's type boosts never apply in practice.

Web search results are never stored in either database (see the design rules in `CLAUDE.md`).
