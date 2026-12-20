from app.services import policies


def test_policy_documents_are_chunked_by_section():
    chunks = policies.load_chunks()
    assert len(chunks) >= 20
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.doc for c in chunks} >= {"Fare Classes and Cancellation Fees", "Refunds", "Changing a Travel Date"}


def test_keyword_retrieval_finds_the_right_policy(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    hits = policies.retrieve("how much checked baggage on an international saver fare")
    assert hits and hits[0].doc == "Baggage Allowance (Flights)"
    hits = policies.retrieve("when will my refund reach my credit card")
    assert hits[0].doc == "Refunds"


def test_context_is_numbered_for_citation(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    ctx = policies.as_context(policies.retrieve("date change fee"))
    assert ctx.startswith("[P1] ")
