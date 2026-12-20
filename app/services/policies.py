"""Retrieval over the travel policy documents in docs/policies (RAG for the Booking agent).

Documents are split by section, embedded with the same OpenAI model as session memory
and stored in a separate Pinecone namespace. When Pinecone is unavailable the module
falls back to keyword ranking, so the Booking agent still cites policies offline.

    python -m app.services.policies ingest     # (re)build the policy namespace
    python -m app.services.policies search "refund for saver fare"
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from app.config import ROOT

POLICY_DIR = ROOT / "docs" / "policies"
NAMESPACE = os.getenv("POLICY_NAMESPACE", "policies")
TOP_K = 3


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    section: str
    text: str


def load_chunks() -> list[Chunk]:
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", raw, re.M).group(1).strip()
        parts = re.split(r"^## ", raw, flags=re.M)
        intro = re.sub(r"^# .+$", "", parts[0], flags=re.M).strip()
        sections = [("Overview", intro)] if intro else []
        sections += [(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1].strip() if "\n" in p else "") for p in parts[1:]]
        for name, body in sections:
            if not body:
                continue
            text = f"{title} — {name}\n{body}"
            cid = hashlib.sha1(f"{path.name}:{name}".encode()).hexdigest()[:16]
            chunks.append(Chunk(cid, title, name, text))
    return chunks


# ------------------------------------------------------------ vector store


def ingest() -> int:
    from app.services.memory import clients

    index, embed = clients()
    chunks = load_chunks()
    vectors = embed.embed_documents([c.text for c in chunks])
    if _namespace_count(index):
        index.delete(delete_all=True, namespace=NAMESPACE)
    index.upsert(namespace=NAMESPACE, vectors=[
        {"id": c.id, "values": v, "metadata": {"doc": c.doc, "section": c.section, "text": c.text}}
        for c, v in zip(chunks, vectors)
    ])
    return len(chunks)


def _namespace_count(index) -> int:
    stats = index.describe_index_stats()
    namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else getattr(stats, "namespaces", {})
    ns = namespaces.get(NAMESPACE)
    return (ns.get("vector_count", 0) if isinstance(ns, dict) else getattr(ns, "vector_count", 0)) if ns else 0


def ensure_ingested() -> None:
    """Called at startup: build the namespace on first run."""
    try:
        from app.services.memory import clients

        if _namespace_count(clients()[0]) == 0:
            logging.info("Ingested %d policy chunks into Pinecone", ingest())
    except Exception:
        logging.exception("Policy ingestion skipped; keyword fallback will be used")


def _vector_search(question: str, k: int) -> list[Chunk]:
    from app.services.memory import clients

    index, embed = clients()
    matches = index.query(namespace=NAMESPACE, vector=embed.embed_query(question), top_k=k, include_metadata=True).matches
    return [Chunk(m.id, m.metadata["doc"], m.metadata["section"], m.metadata["text"]) for m in matches if m.metadata]


# ---------------------------------------------------------- keyword fallback

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an the and or of to for in on at is are be by with my i me can how what when do does it this that from".split())


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


@lru_cache(maxsize=1)
def _keyword_index():
    chunks = load_chunks()
    docs = [Counter(_tokens(c.text)) for c in chunks]
    df = Counter(w for d in docs for w in d)
    return chunks, docs, df


def _keyword_search(question: str, k: int) -> list[Chunk]:
    chunks, docs, df = _keyword_index()
    n, q = len(chunks), _tokens(question)
    def score(d):  # BM25-style term weighting without length normalisation
        return sum(math.log(1 + n / df[w]) * d[w] / (d[w] + 1.2) for w in q if w in d)
    ranked = sorted(zip(chunks, docs), key=lambda cd: score(cd[1]), reverse=True)
    return [c for c, d in ranked[:k] if score(d) > 0]


# ------------------------------------------------------------------ public


def retrieve(question: str, k: int = TOP_K) -> list[Chunk]:
    if os.getenv("PINECONE_API_KEY"):
        try:
            hits = _vector_search(question, k)
            if hits:
                return hits
        except Exception:
            logging.exception("Policy vector search failed; using keyword fallback")
    return _keyword_search(question, k)


def as_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[P{i}] {c.doc} — {c.section}\n{c.text.split(chr(10), 1)[-1]}" for i, c in enumerate(chunks, 1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "ingest":
        print(f"Ingested {ingest()} policy chunks into namespace '{NAMESPACE}'.")
    elif cmd == "search" and len(sys.argv) > 2:
        print(as_context(retrieve(" ".join(sys.argv[2:]))))
    else:
        print("usage: python -m app.services.policies ingest | search <question>")
