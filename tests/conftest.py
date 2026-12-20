import itertools
import os
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")


@pytest.fixture(autouse=True)
def booking_db(tmp_path, monkeypatch):
    """Each test gets a freshly seeded booking database."""
    path = tmp_path / "bookings.db"
    monkeypatch.setenv("BOOKING_DB_PATH", str(path))
    return path


class _Structured:
    def __init__(self, llm, schema):
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        from app.agents import BookingAction, Query, Route

        if self.schema is Route:
            return Route(route=self.llm.route, reason="test")
        if self.schema is BookingAction:
            return BookingAction(**self.llm.action)
        if self.schema is Query:
            return Query(query="test query")
        raise AssertionError(f"unexpected schema {self.schema}")


class FakeLLM:
    """Scripted stand-in for ChatOpenAI so graph tests run offline and deterministically."""

    def __init__(self, route="support", action=None, answer="Test answer."):
        self.route, self.action, self.answer = route, action or {"action": "other"}, answer
        self.prompts = []

    def with_structured_output(self, schema, **_):
        return _Structured(self, schema)

    def invoke(self, messages):
        # A real chat model under the hood, so LangChain callbacks (token counting, tracing) fire.
        self.prompts.append(messages)
        reply = AIMessage(content=self.answer, response_metadata={"model_name": "fake"}, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        return GenericFakeChatModel(messages=itertools.repeat(reply)).invoke(messages)


@pytest.fixture
def fake_llm(monkeypatch):
    def install(**kwargs):
        llm = FakeLLM(**kwargs)
        monkeypatch.setattr("app.agents.get_llm", lambda: llm)
        return llm
    return install
