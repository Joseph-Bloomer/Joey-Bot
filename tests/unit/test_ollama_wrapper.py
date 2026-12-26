"""Unit tests for OllamaWrapper with thinking models (called through /api/chat).

All tests mock requests.post(), so no Ollama is needed.

Run from the project root:
    python -m pytest tests/unit/test_ollama_wrapper.py -v
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

import config
from app.models.ollama_wrapper import THINKING_STARTED, OllamaWrapper

POST = "app.models.ollama_wrapper.requests.post"


def _response(*chunks, status_code=200, text=""):
    """Mock a streamed requests.Response with one JSON object per line."""
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.ok = status_code < 400
    resp.status_code = status_code
    resp.text = text
    resp.iter_lines.return_value = [json.dumps(c).encode() for c in chunks]
    return resp


@pytest.fixture
def llm():
    return OllamaWrapper(model="ollama/qwen", embedding_model="ollama/emb",
                         api_base="http://localhost:1", supports_thinking=True)


class TestThinkingRequest:
    @pytest.mark.parametrize(("think", "max_tokens"), [
        (False, config.CHAT_MAX_TOKENS),
        (True, config.THINKING_MAX_TOKENS),   # reasoning uses up the same limit
    ])
    def test_request_shape(self, llm, think, max_tokens):
        with patch(POST, return_value=_response({"done": True})) as mock_post:
            list(llm.generate("hi", stream=True, think=think))

        args, kwargs = mock_post.call_args
        assert args[0] == "http://localhost:1/api/chat"
        assert kwargs["json"]["model"] == "qwen"
        assert kwargs["json"]["think"] is think
        assert kwargs["json"]["keep_alive"] == config.OLLAMA_KEEP_ALIVE
        assert kwargs["json"]["options"]["num_ctx"] == config.OLLAMA_NUM_CTX
        assert kwargs["json"]["options"]["num_predict"] == max_tokens
        assert kwargs["timeout"] == config.OLLAMA_CHAT_TIMEOUT

    def test_model_without_support_uses_litellm(self):
        llm = OllamaWrapper(model="ollama/gemma", api_base="http://localhost:1")
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi"))])
        with patch("app.models.ollama_wrapper.completion", return_value=[chunk]), \
                patch(POST) as mock_post:
            assert list(llm.generate("hi", stream=True)) == ["Hi"]
        mock_post.assert_not_called()


class TestInternalCalls:
    """Classification, extraction and summaries: thinking off, same num_ctx as chat."""

    @staticmethod
    def _answer(text):
        resp = _response()
        resp.json.return_value = {"message": {"content": text}, "done_reason": "stop"}
        return resp

    @pytest.mark.parametrize(("call", "max_tokens"), [
        (lambda llm: llm.generate("hi"), config.CHAT_MAX_TOKENS),
        (lambda llm: llm.generate_json("hi"), config.CHAT_MAX_TOKENS),
        (lambda llm: llm.generate_json("hi", max_tokens=100), 100),
    ])
    def test_thinking_off_and_shared_context_size(self, llm, call, max_tokens):
        with patch(POST, return_value=self._answer("ok")) as mock_post:
            assert call(llm) == "ok"
        body = mock_post.call_args.kwargs["json"]
        assert body["think"] is False
        assert body["stream"] is False
        assert body["options"]["num_ctx"] == config.OLLAMA_NUM_CTX   # no model reload
        assert body["options"]["num_predict"] == max_tokens

    @pytest.mark.parametrize("failure", [
        {"side_effect": requests.exceptions.ConnectionError("refused")},
        {"return_value": _response(status_code=500, text="boom")},
    ])
    def test_failures_do_not_raise(self, llm, failure):
        with patch(POST, **failure):
            assert llm.generate("hi") == ""
            assert llm.generate_json("hi") is None

    def test_switch_model_updates_thinking_support(self, llm):
        with patch(POST):
            llm.switch_model("gemma3:4b")
            assert llm.supports_thinking is False
            llm.switch_model(next(iter(config.THINKING_MODELS)) + ":latest")
            assert llm.supports_thinking is True


class TestThinkingStream:
    def test_reasoning_is_dropped_and_marker_sent_once(self, llm):
        chunks = [
            {"message": {"thinking": "Let me", "content": ""}},
            {"message": {"thinking": " see", "content": ""}},
            {"message": {"content": "Hel"}},
            {"message": {"content": "lo"}, "done": True, "done_reason": "stop"},
        ]
        with patch(POST, return_value=_response(*chunks)):
            tokens = list(llm.generate("hi", stream=True, think=True))
        assert tokens == [THINKING_STARTED, "Hel", "lo"]

    def test_no_marker_when_thinking_off(self, llm):
        with patch(POST, return_value=_response({"message": {"content": "Hello"}})):
            assert list(llm.generate("hi", stream=True, think=False)) == ["Hello"]

    def test_running_out_of_tokens_before_replying_is_reported(self, llm):
        chunks = [
            {"message": {"thinking": "Hmm"}},
            {"message": {"content": ""}, "done": True, "done_reason": "length"},
        ]
        with patch(POST, return_value=_response(*chunks)):
            tokens = list(llm.generate("hi", stream=True, think=True))
        assert tokens[-1].startswith("[Error:")

    def test_http_error_shows_ollama_message(self, llm):
        resp = _response(status_code=404, text='{"error":"model not found"}')
        with patch(POST, return_value=resp):
            tokens = list(llm.generate("hi", stream=True, think=False))
        assert len(tokens) == 1
        assert tokens[0].startswith("[Error:")
        assert "model not found" in tokens[0]

    def test_error_chunk_mid_stream(self, llm):
        chunks = [{"message": {"content": "He"}}, {"error": "out of memory"}]
        with patch(POST, return_value=_response(*chunks)):
            tokens = list(llm.generate("hi", stream=True, think=False))
        assert tokens == ["He", "[Error: out of memory]"]

    @pytest.mark.parametrize("error", [
        requests.exceptions.ReadTimeout("Read timed out. (read timeout=300)"),
        requests.exceptions.ConnectionError("Read timed out."),   # stalled mid-stream
    ])
    def test_timeout_explains_what_to_do(self, llm, error):
        with patch(POST, side_effect=error):
            tokens = list(llm.generate("hi", stream=True))
        assert len(tokens) == 1
        assert tokens[0].startswith("[Error: Ollama sent nothing for")

    def test_connection_error_does_not_raise(self, llm):
        with patch(POST, side_effect=requests.exceptions.ConnectionError("refused")):
            assert list(llm.generate("hi", stream=True, think=True)) == ["[Error: refused]"]
