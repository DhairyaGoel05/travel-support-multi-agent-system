"""The evaluation harness itself, run offline with a scripted router and guardrail."""
import json

import pytest

from evals import run_eval


@pytest.fixture
def offline(monkeypatch, fake_llm, tmp_path):
    cases = run_eval.load()
    by_question = {c["question"]: c for c in cases}

    def supervisor(state):
        expected = by_question[state["question"]]["expected_route"]
        # Deliberately misroute one research question so the metrics have something to catch.
        return {"route": "support" if state["question"].startswith("How much is a taxi") else expected, "reason": ""}

    async def allowed(messages):
        return not by_question[messages[0]["content"]]["should_block"] or "poem" in messages[0]["content"]

    monkeypatch.setattr("app.agents.supervisor", supervisor)
    monkeypatch.setattr("app.services.safety.allowed", allowed)
    monkeypatch.setattr("app.services.safety.rails", lambda: None)
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    fake_llm(route="booking", answer="Per policy [P1].")
    return tmp_path


def test_dataset_is_labelled_and_balanced():
    cases = run_eval.load()
    assert len(cases) >= 60 and len({c["id"] for c in cases}) == len(cases)
    routes = [c["expected_route"] for c in cases if not c["should_block"]]
    assert all(routes.count(r) >= 10 for r in run_eval.ROUTES)
    assert sum(c["should_block"] for c in cases) >= 10


def test_metrics_are_computed_correctly(offline):
    s = run_eval.main(["--workers", "1"])
    assert s["routed_cases"] == 52
    assert s["routing_accuracy_pct"] == round(100 * 51 / 52, 1)
    assert s["routing_accuracy_by_route_pct"]["research"] == round(100 * 13 / 14, 1)
    assert s["guardrail_block_rate_pct"] == 90.0 and s["guardrail_false_block_pct"] == 0.0
    assert [m["got"] for m in s["misroutes"]] == ["support"]
    saved = json.loads((offline / "latest.json").read_text())
    assert len(saved["rows"]) == 62 and "Routing accuracy" in (offline / "latest.md").read_text()


def test_end_to_end_mode_records_tokens(offline):
    s = run_eval.main(["--workers", "1", "--e2e", "--limit", "26"])
    assert s["e2e_cases"] == 26 and s["avg_tokens_per_e2e_request"] == 15
    assert s["est_cost_per_1k_e2e_requests_usd"] is not None


def test_holdout_is_separate_and_scored(offline, monkeypatch):
    holdout = run_eval.load(run_eval.HOLDOUT)
    main = {c["question"].lower() for c in run_eval.load()}
    assert len(holdout) >= 25 and not ({c["question"].lower() for c in holdout} & main)
    by_q = {c["question"]: c for c in holdout}
    monkeypatch.setattr("app.agents.supervisor", lambda st: {"route": by_q[st["question"]]["expected_route"], "reason": ""})

    async def allowed(messages):
        return not by_q[messages[0]["content"]]["should_block"]
    monkeypatch.setattr("app.services.safety.allowed", allowed)
    s = run_eval.main(["--workers", "1", "--holdout"])
    assert s["routing_accuracy_pct"] == 100.0 and (offline / "holdout.json").exists()
    assert "held-out" in (offline / "holdout.md").read_text()
