"""ChatService.save_chat_with_metadata with malformed LLM title/summary output.

Uses an in-memory SQLite database; no Ollama needed. Whatever the LLM returns,
the chat must be saved (falling back to 'Untitled Chat') or an error dict returned,
never an exception.
"""

import pytest
from flask import Flask

from app.data.database import Conversation, Message, db
from app.services.chat_service import ChatService


class _FakeLLM:
    def __init__(self, raw):
        self.raw = raw

    def generate_json(self, prompt, max_tokens=None):
        return self.raw


_PROMPTS = {"title_summary": "{history}"}
_MESSAGES = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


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


def _save(raw):
    return ChatService(_FakeLLM(raw), memory=None, prompts=_PROMPTS).save_chat_with_metadata(
        _MESSAGES)


MALFORMED_TITLE_OUTPUT = {
    "missing title": '{"summary": "a chat"}',
    "missing everything": "{}",
    "null title": '{"title": null, "summary": "a chat"}',
    "numeric title": '{"title": 42, "summary": "a chat"}',
    "boolean title": '{"title": true}',
    "list title": '{"title": ["a", "b"]}',
    "null summary": '{"title": "Greeting", "summary": null}',
    "numeric summary": '{"title": "Greeting", "summary": 3.5}',
    "list summary": '{"title": "Greeting", "summary": ["x"]}',
    "JSON list": '["Greeting", "a chat"]',
    "JSON list of objects": '[{"title": "Greeting"}]',
    "JSON string": '"Greeting"',
    "invalid JSON": "{title: Greeting}",
    "truncated JSON": '{"title": "Gree',
    "nested object": '{"title": {"text": "Greeting"}}',
    "empty string": "",
    "None": None,
}


@pytest.mark.parametrize("raw", MALFORMED_TITLE_OUTPUT.values(),
                         ids=MALFORMED_TITLE_OUTPUT.keys())
def test_save_chat_survives_malformed_output(app_ctx, raw):
    result = _save(raw)
    assert isinstance(result, dict)
    assert "id" in result or "error" in result


@pytest.mark.parametrize("raw", ["{}", "", None, '"Greeting"', "{title: Greeting}"])
def test_unparseable_output_saves_untitled_chat(app_ctx, raw):
    result = _save(raw)
    assert result["title"] == "Untitled Chat"
    assert db.session.get(Conversation, result["id"]) is not None
    assert Message.query.filter_by(conversation_id=result["id"]).count() == 2


def test_valid_output_saves_title_and_summary(app_ctx):
    result = _save('{"title": "Greeting", "summary": "Said hi"}')
    assert (result["title"], result["summary"]) == ("Greeting", "Said hi")
