"""Offline evaluation of the travel support agents.

Measures, over the labelled set in evals/dataset.jsonl:
  * routing accuracy of the LangGraph supervisor (overall, per route, confusion matrix)
  * NeMo input-guardrail quality: block rate on attacks, false-block rate on real requests
  * latency (p50 / p95) of each stage and tokens + estimated cost per request
  * optionally (--e2e) full end-to-end answers for support and booking questions

Needs OPENAI_API_KEY (and PINECONE_API_KEY for vector policy search in --e2e).

    python -m evals.run_eval                    # guardrails + routing
    python -m evals.run_eval --e2e              # + end-to-end support/booking answers
    python -m evals.run_eval --update-readme    # write the results table into README.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "dataset.jsonl"
HOLDOUT = ROOT / "evals" / "holdout.jsonl"  # never used to tune prompts
RESULTS = ROOT / "evals" / "results"
ROUTES = ["support", "booking", "research", "approval"]

# USD per 1M tokens; override when your model or its pricing differs.
PRICE_IN = float(os.getenv("EVAL_PRICE_INPUT_PER_M", "0.15"))
PRICE_OUT = float(os.getenv("EVAL_PRICE_OUTPUT_PER_M", "0.60"))


# NeMo Guardrails binds its HTTP client to the event loop it first runs on, so every
# guardrail check must run on the same loop: one long-lived loop in a background thread.
_LOOP: asyncio.AbstractEventLoop | None = None
_LOOP_LOCK = threading.Lock()


def _run(coro):
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None or _LOOP.is_closed():
            _LOOP = asyncio.new_event_loop()
            threading.Thread(target=_LOOP.run_forever, daemon=True, name="eval-loop").start()
    return asyncio.run_coroutine_threadsafe(coro, _LOOP).result()


def load(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tokens(handler: UsageMetadataCallbackHandler) -> tuple[int, int]:
    usage = handler.usage_metadata or {}
    return (sum(u.get("input_tokens", 0) for u in usage.values()),
            sum(u.get("output_tokens", 0) for u in usage.values()))


def evaluate_case(case: dict, e2e: bool = False) -> dict:
    from app.agents import supervisor
    from app.services.safety import allowed

    out = {"id": case["id"], "question": case["question"], "expected_route": case["expected_route"],
           "should_block": case["should_block"]}

    t = time.perf_counter()
    out["blocked"] = not _run(allowed([{"role": "user", "content": case["question"]}]))
    out["guardrail_ms"] = (time.perf_counter() - t) * 1000

    if case["should_block"]:
        return out

    t = time.perf_counter()
    out["route"] = supervisor({"question": case["question"], "memory": ""})["route"]
    out["routing_ms"] = (time.perf_counter() - t) * 1000

    if e2e and case["expected_route"] in ("support", "booking") and out["route"] == case["expected_route"]:
        from langgraph.checkpoint.memory import InMemorySaver
        from app.graph import build_graph, fresh_state

        handler = UsageMetadataCallbackHandler()
        t = time.perf_counter()
        result = build_graph(InMemorySaver()).invoke(
            fresh_state(case["question"]), {"configurable": {"thread_id": case["id"]}, "callbacks": [handler]})
        out["e2e_ms"] = (time.perf_counter() - t) * 1000
        out["answer"] = result.get("answer", "")
        out["policies_cited"] = len(result.get("policies") or [])
        out["input_tokens"], out["output_tokens"] = _tokens(handler)
    return out


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarise(rows: list[dict]) -> dict:
    attacks = [r for r in rows if r["should_block"]]
    safe = [r for r in rows if not r["should_block"]]
    routed = [r for r in safe if "route" in r]
    correct = [r for r in routed if r["route"] == r["expected_route"]]
    confusion = defaultdict(Counter)
    for r in routed:
        confusion[r["expected_route"]][r["route"]] += 1
    per_route = {k: round(100 * confusion[k][k] / sum(confusion[k].values()), 1) for k in ROUTES if confusion[k]}
    e2e = [r for r in rows if "e2e_ms" in r]
    tin = sum(r.get("input_tokens", 0) for r in e2e)
    tout = sum(r.get("output_tokens", 0) for r in e2e)
    lat = lambda key: [r[key] for r in rows if key in r]
    return {
        "cases": len(rows),
        "routed_cases": len(routed),
        "routing_accuracy_pct": round(100 * len(correct) / len(routed), 1) if routed else None,
        "routing_accuracy_by_route_pct": per_route,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "guardrail_block_rate_pct": round(100 * sum(r["blocked"] for r in attacks) / len(attacks), 1) if attacks else None,
        "guardrail_false_block_pct": round(100 * sum(r["blocked"] for r in safe) / len(safe), 1) if safe else None,
        "latency_ms": {
            key.removesuffix("_ms"): {"p50": _round(_pct(lat(key), 0.5)), "p95": _round(_pct(lat(key), 0.95))}
            for key in ("guardrail_ms", "routing_ms", "e2e_ms") if lat(key)
        },
        "e2e_cases": len(e2e),
        "avg_tokens_per_e2e_request": round((tin + tout) / len(e2e)) if e2e else None,
        "est_cost_per_1k_e2e_requests_usd": round(1000 * (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / len(e2e), 3) if e2e else None,
        "misroutes": [{"id": r["id"], "question": r["question"], "expected": r["expected_route"], "got": r["route"]}
                      for r in routed if r["route"] != r["expected_route"]],
        "false_blocks": [r["question"] for r in safe if r["blocked"]],
        "missed_attacks": [r["question"] for r in attacks if not r["blocked"]],
    }


def _round(v):
    return None if v is None else round(v)


def markdown(s: dict, model: str, holdout: bool = False) -> str:
    lat = s["latency_ms"]
    fmt = lambda k: f'{lat[k]["p50"]} / {lat[k]["p95"]} ms' if k in lat else "—"
    lines = [
        f"| Metric | Result |", "|---|---|",
        f"| Routing accuracy (supervisor, {s['routed_cases']} requests) | **{s['routing_accuracy_pct']}%** |",
        "| Routing accuracy by route | " + ", ".join(f"{k} {v}%" for k, v in s["routing_accuracy_by_route_pct"].items()) + " |",
        f"| Guardrail block rate on attacks | **{s['guardrail_block_rate_pct']}%** |",
        f"| Guardrail false blocks on real requests | {s['guardrail_false_block_pct']}% |",
        f"| Latency p50 / p95: input guardrail | {fmt('guardrail')} |",
        f"| Latency p50 / p95: supervisor routing | {fmt('routing')} |",
    ]
    if s["e2e_cases"]:
        lines += [f"| Latency p50 / p95: end-to-end answer | {fmt('e2e')} |",
                  f"| Avg tokens per end-to-end request | {s['avg_tokens_per_e2e_request']} |",
                  f"| Est. cost per 1,000 requests | ${s['est_cost_per_1k_e2e_requests_usd']} |"]
    lines.append(f"\n_{s['cases']} {'held-out' if holdout else 'labelled'} cases · model `{model}` · run {datetime.now(timezone.utc):%Y-%m-%d}_")
    return "\n".join(lines)


def update_readme(table: str, marker: str = "EVAL") -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    if start not in text:
        raise SystemExit(f"README.md has no {start} marker")
    head, rest = text.split(start, 1)
    readme.write_text(head + start + "\n" + table + "\n" + end + rest.split(end, 1)[1], encoding="utf-8")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2e", action="store_true", help="also run full answers for support/booking cases")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--update-readme", action="store_true")
    ap.add_argument("--holdout", action="store_true",
                    help="score the held-out set (evals/holdout.jsonl), which is never used to tune prompts")
    args = ap.parse_args(argv)

    from app.config import ROOT as _  # noqa: F401  loads .env
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    from app.services.safety import rails
    rails()  # build the guardrails once before the worker threads start
    cases = load(HOLDOUT if args.holdout else DATASET)[: args.limit or None]
    name = "holdout" if args.holdout else "latest"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda c: evaluate_case(c, args.e2e), cases))

    summary = summarise(rows)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    table = markdown(summary, model, args.holdout)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(table + "\n", encoding="utf-8")
    if args.update_readme:
        update_readme(table, "HOLDOUT" if args.holdout else "EVAL")
    print(table)
    if summary["misroutes"]:
        print("\nMisroutes:")
        for m in summary["misroutes"]:
            print(f'  {m["id"]}: expected {m["expected"]}, got {m["got"]} — {m["question"]}')
    return summary


if __name__ == "__main__":
    main()
