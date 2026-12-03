"""MemoryService fact extraction with malformed LLM output.

extract_semantic_facts() must return a list of strings whatever the LLM returns, so
process_semantic_memory() never hands store_facts a non-string fact. Its callers
(ChatService.auto_summarize, the orchestrator's POST_PROCESS stage) also catch any
exception as a safety net; see test_failure_isolation.py.
"""

from unittest.mock import MagicMock, patch

import pytest

from app.services.memory_service import MemoryService


def _service(raw):
    svc = MemoryService.__new__(MemoryService)  # skip __init__: no Qdrant on disk
    svc.llm = MagicMock()
    svc.llm.generate_json.return_value = raw
    svc.llm.get_embedding.return_value = [0.1] * 8
    svc.prompts = {"fact_extraction": "{messages_text}"}
    svc.enabled = True
    svc.similarity_threshold = 0.9
    svc.store = MagicMock()
    svc.store.count.return_value = 0
    svc.retriever = MagicMock()
    return svc


MALFORMED_FACT_OUTPUT = {
    "empty list": "[]",
    "list with null": '["User lives in Leeds", null]',
    "list of numbers": "[1, 2, 3]",
    "list of objects": '[{"fact": "User lives in Leeds"}]',
    "nested lists": '[["User lives in Leeds"]]',
    "mixed types": '[true, "User lives in Leeds", 4.5, {"a": 1}]',
    "object instead of list": '{"facts": "User lives in Leeds"}',
    "object wrapping list": '{"facts": ["User lives in Leeds"]}',
    "JSON string": '"User lives in Leeds"',
    "invalid JSON": "[User lives in Leeds]",
    "truncated JSON": '["User lives in Leeds", "User li',
    "prose": "No facts found.",
    "empty string": "",
    "None": None,
}


@pytest.mark.parametrize("raw", MALFORMED_FACT_OUTPUT.values(),
                         ids=MALFORMED_FACT_OUTPUT.keys())
def test_extract_returns_list_of_strings(raw):
    facts = _service(raw).extract_semantic_facts("User: hi")
    assert isinstance(facts, list)
    assert all(isinstance(f, str) for f in facts)


@pytest.mark.parametrize("raw", MALFORMED_FACT_OUTPUT.values(),
                         ids=MALFORMED_FACT_OUTPUT.keys())
def test_process_semantic_memory_survives_malformed_output(raw):
    stored = _service(raw).process_semantic_memory(1, "User: hi", [])
    assert isinstance(stored, int)


def test_valid_facts_are_stored():
    svc = _service('["User lives in Leeds", "User has a dog named Rex"]')
    assert svc.process_semantic_memory(1, "User: hi", []) == 2
    assert svc.store.add_memory.call_count == 2


def test_string_facts_kept_from_mixed_list():
    facts = _service('["User lives in Leeds", null, 3]').extract_semantic_facts("x")
    assert facts == ["User lives in Leeds"]


def test_dropped_non_string_facts_are_logged():
    with patch("app.services.memory_service.logger") as log:
        facts = _service('[{"fact": "User lives in Leeds"}, "User has a dog"]') \
            .extract_semantic_facts("x")
    assert facts == ["User has a dog"]
    message = log.warning.call_args.args[0] % log.warning.call_args.args[1:]
    assert "dropped 1 non-string item(s) of type dict" in message
    assert "Leeds" not in message                  # no user facts in the log


def test_all_string_facts_log_nothing():
    with patch("app.services.memory_service.logger") as log:
        _service('["User lives in Leeds"]').extract_semantic_facts("x")
    log.warning.assert_not_called()
