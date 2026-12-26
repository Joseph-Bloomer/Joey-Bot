"""Unit tests for pipeline stage failures: the reply goes ahead and the failure is reported.

All services are mocks, so no Ollama, Qdrant or network is needed.

Run from the project root:
    python -m pytest tests/unit/test_orchestrator.py -v
"""

import json
from unittest.mock import MagicMock

import pytest

from app.services.orchestrator import ChatOrchestrator


@pytest.fixture
def orch():
    orchestrator = ChatOrchestrator(
        gatekeeper=MagicMock(), retriever=MagicMock(), chat_service=MagicMock(),
        memory_service=MagicMock(), local_llm=MagicMock())
    orchestrator.web_search = MagicMock(enabled=True, is_available=True, unavailable_reason=None)
    return orchestrator


def _search(orch, memory_need="WEB_SEARCH", search_mode="auto"):
    """Run only the web search stage. Returns (events, errors recorded for the dashboard)."""
    ctx = {"user_message": "news?", "search_mode": search_mode, "web_results": None,
           "classification": {"memory_need": memory_need}, "timings": {}, "errors": []}
    events = [json.loads(e.removeprefix("data: ")) for e in orch._stage_web_search(ctx)]
    return events, [(e["stage"], e["error"]) for e in ctx["errors"]]


class TestWebSearchFailuresAreReported:
    def test_provider_error(self, orch):
        orch.web_search.search.return_value = {
            "results": [], "query": "news?", "result_count": 0, "error": "No credits."}
        events, errors = _search(orch)
        assert events == [{"searching": True}, {"search_error": "No credits."}]
        assert errors == [("WEB_SEARCH", "No credits.")]

    def test_unexpected_exception(self, orch):
        orch.web_search.search.side_effect = RuntimeError("boom")
        events, errors = _search(orch)
        assert events == [{"searching": True}, {"search_error": "boom"}]
        assert errors == [("WEB_SEARCH", "boom")]

    @pytest.mark.parametrize("search_mode", ["auto", "on"])
    def test_not_set_up(self, orch, search_mode):
        orch.web_search.is_available = False
        orch.web_search.unavailable_reason = "No key."
        events, errors = _search(orch, search_mode=search_mode)
        assert events == [{"search_error": "No key."}]
        assert errors == [("WEB_SEARCH", "No key.")]
        orch.web_search.search.assert_not_called()

    def test_success_reports_nothing(self, orch):
        orch.web_search.search.return_value = {
            "results": [{"title": "t"}], "query": "news?", "result_count": 1, "error": None}
        assert _search(orch) == ([{"searching": True}], [])

    @pytest.mark.parametrize(("memory_need", "search_mode", "enabled"), [
        ("NONE", "auto", True),            # no search needed
        ("WEB_SEARCH", "off", True),       # user turned it off
        ("WEB_SEARCH", "auto", False),     # turned off in config.py
    ])
    def test_no_search_wanted_reports_nothing(self, orch, memory_need, search_mode, enabled):
        orch.web_search.enabled = orch.web_search.is_available = enabled
        assert _search(orch, memory_need, search_mode) == ([], [])


def test_classifier_failure_falls_back_to_semantic(orch):
    """The gatekeeper may raise; this stage is what fails open."""
    orch.gatekeeper.classify.side_effect = ConnectionError("connection refused")
    ctx = {"user_message": "hello", "recent_messages": [], "timings": {}, "errors": []}
    orch._stage_classify(ctx)
    assert ctx["classification"]["memory_need"] == "SEMANTIC"
    assert ctx["classification"]["confidence"] == 0.0
    assert [e["stage"] for e in ctx["errors"]] == ["CLASSIFY"]
