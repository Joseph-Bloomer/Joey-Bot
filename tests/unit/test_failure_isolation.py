"""Failure isolation: one failing call or one bad record degrades only its own step.

(a) generate / generate_json raising IndexError (e.g. an empty `choices` list):
    OllamaWrapper keeps its "never raises" contract, and auto_summarize and fact
    extraction degrade instead of raising into POST /message.
(b) POST_PROCESS: a candidate with bad metadata doesn't stop the other access updates
    or fact extraction.
(c) consolidate: a cluster with bad data doesn't stop the other clusters, and a full
    cycle still reaches prune.
No Ollama or Qdrant needed.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask

import config
from app.data.database import Conversation, Message, db
from app.models.ollama_wrapper import OllamaWrapper
from app.services.chat_service import ChatService
from app.services.memory_lifecycle import MemoryLifecycle
from app.services.memory_service import MemoryService
from app.services.orchestrator import ChatOrchestrator

# ---------------------------------------------------------------------------
# (a) IndexError from the model
# ---------------------------------------------------------------------------

EMPTY_CHOICES = SimpleNamespace(choices=[])        # completion() with no choices


class TestOllamaWrapperNeverRaises:
    @pytest.fixture
    def llm(self):
        return OllamaWrapper(model="ollama/test", embedding_model="ollama/emb",
                             api_base="http://localhost:1")

    def test_generate_returns_empty_string(self, llm):
        with patch("app.models.ollama_wrapper.completion", return_value=EMPTY_CHOICES):
            assert llm.generate("hi", stream=False) == ""

    def test_generate_json_returns_none(self, llm):
        with patch("app.models.ollama_wrapper.completion", return_value=EMPTY_CHOICES):
            assert llm.generate_json("hi") is None

    def test_stream_yields_error_token(self, llm):
        def broken_stream():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="He"))])
            raise IndexError("list index out of range")

        with patch("app.models.ollama_wrapper.completion", return_value=broken_stream()):
            tokens = list(llm.generate("hi", stream=True))
        assert tokens[0] == "He"
        assert tokens[-1].startswith("[Error:")

    def test_get_embedding_returns_none(self, llm):
        with patch("app.models.ollama_wrapper.embedding", return_value=SimpleNamespace(data=[])):
            assert llm.get_embedding("hi") is None


@pytest.fixture
def app_ctx():
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
    db.init_app(app)
    with app.app_context():
        db.create_all()
        yield
        db.session.remove()
        db.drop_all()


def _conversation_due_for_summary():
    convo = Conversation(title="t")
    db.session.add(convo)
    db.session.flush()
    n = config.MAX_RECENT_MESSAGES + max(config.UNSUMMARIZED_THRESHOLD,
                                         config.MIN_MESSAGES_TO_SUMMARIZE) + 1
    for i in range(n):
        db.session.add(Message(conversation_id=convo.id,
                               role="user" if i % 2 == 0 else "assistant",
                               content=f"message {i}"))
    db.session.commit()
    return convo.id


def _chat_service(llm, memory=None):
    return ChatService(llm, memory or MagicMock(),
                       prompts={"rolling_summary": "{existing_summary} {new_messages}"})


class TestAutoSummarizeDegrades:
    def test_generate_raising_returns_false(self, app_ctx):
        convo_id = _conversation_due_for_summary()
        llm = MagicMock()
        llm.generate.side_effect = IndexError("list index out of range")
        assert _chat_service(llm).auto_summarize(convo_id) is False

    def test_fact_extraction_raising_keeps_summary(self, app_ctx):
        convo_id = _conversation_due_for_summary()
        llm = MagicMock()
        llm.generate.return_value = "A summary."
        memory = MagicMock()
        memory.process_semantic_memory.side_effect = IndexError("list index out of range")
        assert _chat_service(llm, memory).auto_summarize(convo_id) is True
        assert db.session.get(Conversation, convo_id).rolling_summary == "A summary."


def test_extract_semantic_facts_survives_generate_json_raising():
    svc = MemoryService.__new__(MemoryService)       # skip __init__: no Qdrant on disk
    svc.llm = MagicMock()
    svc.llm.generate_json.side_effect = IndexError("list index out of range")
    svc.prompts = {"fact_extraction": "{messages_text}"}
    assert svc.extract_semantic_facts("User: hi") == []


# ---------------------------------------------------------------------------
# (b) POST_PROCESS: one bad candidate
# ---------------------------------------------------------------------------

def test_post_process_isolates_bad_candidate():
    memories = {
        "good-1": {"metadata": {"access_count": 1}},
        "bad": {"metadata": {"access_count": "3"}},      # string: "3" + 1 -> TypeError
        "good-2": {"metadata": {"access_count": 0}},
    }
    memory_service = MagicMock()
    memory_service.store.get_memory.side_effect = memories.get
    memory_service.process_semantic_memory.return_value = 2
    orch = ChatOrchestrator(gatekeeper=MagicMock(), retriever=MagicMock(),
                            chat_service=MagicMock(), memory_service=memory_service,
                            local_llm=MagicMock())
    ctx = {
        "scored_candidates": [{"memory_id": m} for m in memories],
        "conversation_id": 1, "user_message": "hi", "response_text": "hello",
        "errors": [], "timings": {},
    }

    orch._stage_post_process(ctx)

    updated = [c.args[0] for c in memory_service.store.update_metadata.call_args_list]
    assert updated == ["good-1", "good-2"]
    memory_service.process_semantic_memory.assert_called_once()
    assert ctx["errors"] == []                     # handled per item, not a stage failure


# ---------------------------------------------------------------------------
# (c) consolidate: one bad cluster
# ---------------------------------------------------------------------------

def _mem(pid, importance=0.5):
    return {"point_id": pid, "text": f"fact {pid} about the user",
            "metadata": {"importance": importance, "strength": 0.1},
            "embedding": [0.1, 0.2]}


@pytest.fixture
def lifecycle():
    memory_service = MagicMock()
    memory_service.prompts = {"memory_consolidation": "{memories_text}"}
    memory_service.llm.generate.return_value = "Consolidated fact about the user."
    memory_service.llm.get_embedding.return_value = [0.1, 0.2]
    memory_service.compute_fact_hash = MemoryService.compute_fact_hash
    lc = MemoryLifecycle(store=MagicMock(), memory_service=memory_service)
    bad = [_mem("b1", importance="high"), _mem("b2")]   # float("high") -> ValueError
    good = [_mem("g1"), _mem("g2")]
    rows = [(m["point_id"], m["text"], m["metadata"], m["embedding"]) for m in bad + good]
    lc._scroll_all_memories = MagicMock(return_value=rows)
    lc._greedy_cluster = MagicMock(return_value=[bad, good])
    return lc


def test_consolidate_isolates_bad_cluster(lifecycle):
    stats = lifecycle.consolidate()
    assert stats["memories_consolidated"] == 2               # the good cluster only
    assert lifecycle.store.add_memory.call_count == 1
    marked = [c.args[0] for c in lifecycle.store.set_payload_by_point_id.call_args_list]
    assert marked == ["g1", "g2"]


def test_full_cycle_still_prunes(lifecycle):
    lifecycle.decay_all_strengths = MagicMock(return_value={})
    lifecycle.prune = MagicMock(return_value={"pruned": 0})
    result = lifecycle.run_full_cycle()
    lifecycle.prune.assert_called_once()
    assert result["consolidation"]["memories_consolidated"] == 2


def test_failed_summary_commit_does_not_break_request(app_ctx):
    """Mirrors POST /message: save the message, auto_summarize, then read msg.id."""
    from sqlalchemy import event

    convo_id = _conversation_due_for_summary()
    msg = Message(conversation_id=convo_id, role="assistant", content="latest")
    db.session.add(msg)
    db.session.commit()                       # expires msg: msg.id needs a refresh

    def fail_flush(*_args):
        raise RuntimeError("database is locked")

    llm = MagicMock()
    llm.generate.return_value = "A summary."
    event.listen(Conversation, "before_update", fail_flush)
    try:
        assert _chat_service(llm).auto_summarize(convo_id) is False
    finally:
        event.remove(Conversation, "before_update", fail_flush)

    assert msg.id is not None                 # PendingRollbackError without rollback
    assert db.session.get(Conversation, convo_id).rolling_summary in ("", None)
