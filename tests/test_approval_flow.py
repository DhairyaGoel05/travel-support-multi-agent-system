"""End-to-end LangGraph flows: supervisor -> approval -> MCP booking server, with a scripted LLM."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import build_graph, fresh_state
from app.services import booking_tools

CFG = {"configurable": {"thread_id": "t1"}}


def run(question, **llm):
    graph = build_graph(InMemorySaver())
    return graph, graph.invoke(fresh_state(question), CFG)


def test_cancel_is_quoted_then_executed_after_approval(fake_llm):
    fake_llm(route="approval", action={"action": "cancel", "booking_ref": "trv1004", "last_name": "Khan"})
    graph, first = run("Cancel booking TRV1004, last name Khan")
    proposal = first["__interrupt__"][0].value
    assert "Cancel TRV1004" in proposal["operation"] and "Refund ₹" in proposal["operation"]
    assert booking_tools.call("get_booking", booking_ref="TRV1004", last_name="Khan")["status"] == "confirmed"

    done = graph.invoke(Command(resume={"approved": True, "approval_id": "appr-test-1"}), CFG)
    assert done["trusted"] is True and "is cancelled" in done["answer"]
    assert booking_tools.call("get_booking", booking_ref="TRV1004", last_name="Khan")["status"] == "cancelled"


def test_declined_request_changes_nothing(fake_llm):
    fake_llm(route="approval", action={"action": "change_date", "booking_ref": "TRV1002",
                                       "last_name": "Verma", "new_date": "2027-02-20"})
    graph, first = run("Move TRV1002 to 20 Feb")
    assert "Change fee ₹3,000" in first["__interrupt__"][0].value["operation"]
    done = graph.invoke(Command(resume={"approved": False, "approval_id": "appr-test-2"}), CFG)
    assert "declined" in done["answer"]
    assert booking_tools.call("get_booking", booking_ref="TRV1002", last_name="Verma")["travel_date"] == "2027-02-02"


def test_missing_details_are_requested_without_interrupt(fake_llm):
    fake_llm(route="approval", action={"action": "cancel"})
    _, result = run("Please cancel my booking")
    assert "__interrupt__" not in result
    assert "booking reference and last name" in result["answer"] and result["trusted"]


def test_unknown_booking_is_refused_before_approval(fake_llm):
    fake_llm(route="approval", action={"action": "cancel", "booking_ref": "TRV9999", "last_name": "Ghost"})
    _, result = run("Cancel TRV9999 Ghost")
    assert "__interrupt__" not in result and "No booking matches" in result["answer"]


def test_other_sensitive_actions_still_need_approval(fake_llm):
    fake_llm(route="approval", action={"action": "other"})
    graph, first = run("Upgrade my seat to business")
    assert first["__interrupt__"]
    done = graph.invoke(Command(resume={"approved": True, "approval_id": "appr-test-3"}), CFG)
    assert "No external booking changes" in done["answer"]


def test_booking_questions_are_grounded_in_policies(fake_llm, monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    llm = fake_llm(route="booking", answer="Saver fares are non-refundable within 30 days [P1].")
    _, result = run("Can I get a refund on a saver fare 10 days before travel?")
    assert result["policies"] and "[P1]" in llm.prompts[-1][1][1]
