import os
import uuid

import pytest
from langgraph.types import Command

from app.services import store as store_mod


def test_memory_store_roundtrip():
    s = store_mod.MemoryStore()
    assert not s.has_session("a") and not s.has_session(None)
    s.add_session("a")
    s.set_pending("a", "tok", "cancel it")
    assert s.has_session("a") and s.get_pending("a") == ("tok", "cancel it")
    s.clear_pending("a")
    assert s.get_pending("a") is None


pg = pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to run Postgres tests")


@pytest.fixture
def postgres(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    store_mod._pool.cache_clear()
    store_mod.store.cache_clear()
    yield
    store_mod._pool().close()
    store_mod._pool.cache_clear()
    store_mod.store.cache_clear()


@pg
def test_postgres_store_roundtrip(postgres):
    s = store_mod.store()
    assert isinstance(s, store_mod.PostgresStore)
    sid = uuid.uuid4().hex
    s.add_session(sid)
    s.set_pending(sid, "tok1", "q1")
    s.set_pending(sid, "tok2", "q2")
    assert s.get_pending(sid) == ("tok2", "q2")
    s.clear_pending(sid)
    assert s.get_pending(sid) is None and s.has_session(sid)


@pg
def test_pending_approval_survives_a_restart(postgres, fake_llm):
    """Build the graph, pause on approval, 'restart' with a new graph object, then resume."""
    from app.graph import build_graph, fresh_state
    from app.services import booking_tools

    fake_llm(route="approval", action={"action": "cancel", "booking_ref": "TRV1003", "last_name": "Iyer"})
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    first = build_graph(store_mod.checkpointer()).invoke(fresh_state("cancel TRV1003 Iyer"), cfg)
    assert first["__interrupt__"]

    restarted = build_graph(store_mod.checkpointer())
    done = restarted.invoke(Command(resume={"approved": True, "approval_id": "appr-restart"}), cfg)
    assert "is cancelled" in done["answer"]
    assert booking_tools.call("get_booking", booking_ref="TRV1003", last_name="Iyer")["status"] == "cancelled"
