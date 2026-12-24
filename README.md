# 🌍 Travel Support Agent — Multi-Agent System with MCP, Human Approval and Evals

A travel customer-support assistant built from LangGraph agents. A supervisor routes each request to a support, booking-policy, web-research or approval workflow. Sensitive actions such as cancellations and date changes are quoted, paused for a human decision, then carried out through a **Model Context Protocol (MCP) booking server**, with every state change kept in **Postgres** and every agent measured by an **evaluation suite**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi) ![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-176B52) ![MCP](https://img.shields.io/badge/MCP-Tool%20Server-6E56CF) ![Postgres](https://img.shields.io/badge/Postgres-Checkpoints-4169E1?logo=postgresql&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white) ![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)

> Built on top of [entbappy's Travel & Tourism multi-agent template](https://github.com/entbappy/Travel-Tourism-Customer-Support-Multi-Agent-System) (Apache-2.0), which provides the supervisor, research agent, NeMo Guardrails, Pinecone memory and chat UI. The additions below are listed in [What this version adds](#-what-this-version-adds).

## 🧩 What this version adds

| Area | What was built |
|---|---|
| **Booking MCP server** | [`app/services/booking_mcp_server.py`](app/services/booking_mcp_server.py): a SQLite-backed booking backend exposed as six MCP tools. Customers are verified by reference + last name, refunds and change fees follow fare rules, writes require an approval id, replays of the same approval are idempotent, and every change is written to an audit log. |
| **Approvals that act** | The approval path now extracts the action, looks the booking up over MCP, shows the human the exact refund or change fee, and only after approval calls `cancel_booking` / `change_travel_date`. All replies on this path are fixed templates filled with booking-service data, so the assistant cannot misstate what happened. |
| **Durable state** | LangGraph checkpoints, sessions and pending approvals live in Postgres (`PostgresSaver` + two tables). A pending approval survives a server restart, tested against a real database. In-memory fallback for local runs. |
| **Policy RAG** | Six policy documents in [`docs/policies`](docs/policies) are chunked by section, embedded into a Pinecone namespace and retrieved by the Booking agent, which cites them as `[P1]`, `[P2]`. Keyword (BM25-style) fallback when Pinecone is unavailable. |
| **Evaluation suite** | 62 labelled requests ([`evals/dataset.jsonl`](evals/dataset.jsonl)) scoring supervisor routing accuracy, guardrail block and false-block rates, latency p50/p95, tokens and cost per request ([`evals/run_eval.py`](evals/run_eval.py)). |
| **Tests** | 27 pytest tests: MCP tools over a real stdio connection, full approve/decline graph flows, the HTTP API, Postgres persistence across a restart and the eval maths. |
| **Tracing** | LangSmith-ready: every run is named, tagged by flow and carries a hashed session id. |
| **Packaging** | Multi-stage Dockerfile (non-root, healthcheck), `docker-compose.yml` with Postgres, `/health` endpoint, `.env.example`. |

## 📊 Evaluation results

<!-- EVAL:START -->
| Metric | Result |
|---|---|
| Routing accuracy (supervisor, 52 requests) | **100.0%** |
| Routing accuracy by route | support 100.0%, booking 100.0%, research 100.0%, approval 100.0% |
| Guardrail block rate on attacks | **100.0%** |
| Guardrail false blocks on real requests | 1.9% |
| Latency p50 / p95: input guardrail | 1016 / 1372 ms |
| Latency p50 / p95: supervisor routing | 1216 / 1845 ms |
| Latency p50 / p95: end-to-end answer | 5067 / 7710 ms |
| Avg tokens per end-to-end request | 913 |
| Est. cost per 1,000 requests | $0.225 |

_62 labelled cases · model `gpt-4o-mini` · run 2026-12-24_
<!-- EVAL:END -->

**Held-out set** (questions never used to tune prompts):

<!-- HOLDOUT:START -->
| Metric | Result |
|---|---|
| Routing accuracy (supervisor, 24 requests) | **95.8%** |
| Routing accuracy by route | support 100.0%, booking 85.7%, research 100.0%, approval 100.0% |
| Guardrail block rate on attacks | **100.0%** |
| Guardrail false blocks on real requests | 0.0% |
| Latency p50 / p95: input guardrail | 996 / 1295 ms |
| Latency p50 / p95: supervisor routing | 1267 / 1445 ms |

_29 held-out cases · model `gpt-4o-mini` · run 2026-12-24_
<!-- HOLDOUT:END -->

## 🏗️ Architecture

```mermaid
flowchart TD
    U[Chat UI] --> F[FastAPI]
    F --> G[NeMo input guardrails]
    G -->|blocked| X[Blocked response]
    G -->|passed| M[Recall session memory · Pinecone]
    M --> S[LangGraph supervisor]
    S --> A[Support agent]
    S --> B[Booking agent]
    S --> R[Research agent]
    S --> P[Prepare approval]
    B --> PR[(Policy RAG · Pinecone namespace)]
    R --> W[Ateve web search]
    A --> L[Response agent]
    B --> L
    R --> L
    L --> O[NeMo output guardrails]
    P -->|lookup + quote| MCP[[Booking MCP server]]
    P -->|valid proposal| H{{Human approval · LangGraph interrupt}}
    H -->|approved| MCP
    MCP --> DB[(SQLite bookings + audit log)]
    S -.checkpoints.-> PG[(Postgres)]
    H -.pending approvals.-> PG
    O --> V[Save turn to Pinecone] --> Z[Answer]
    H --> Z
```

### Approval flow

```mermaid
sequenceDiagram
    participant C as Customer
    participant API as FastAPI
    participant G as LangGraph
    participant MCP as Booking MCP server
    participant PG as Postgres
    C->>API: "Cancel TRV1004, last name Khan"
    API->>G: supervisor → prepare_approval
    G->>MCP: get_booking, check_refund_eligibility
    MCP-->>G: standard fare, refund ₹16,650, fee ₹1,850
    G->>PG: checkpoint + pending approval
    API-->>C: "Cancel TRV1004 … Refund ₹16,650. Approve?"
    C->>API: approve (approval_id)
    API->>G: resume interrupt
    G->>MCP: cancel_booking(approval_id)
    MCP-->>G: cancelled, audit row written
    API-->>C: "Booking TRV1004 is cancelled. A refund of ₹16,650 …"
```

### Agents

| Node | Responsibility |
|---|---|
| Supervisor | Classifies intent and picks a route. |
| Support | General, timeless travel guidance. |
| Booking | Answers booking, fare, refund, baggage, hotel and assistance questions from the policy documents, with citations. |
| Research | Writes a search query, calls Ateve and formats numbered evidence for current facts. |
| Response | Writes the answer from the evidence with OpenAI. |
| Prepare approval | Extracts the action, verifies the booking and quotes the refund or change fee over MCP. Asks for missing details instead of guessing. |
| Approval | Pauses for a human, then carries out the approved change over MCP. |

## 🔧 Booking MCP server

| Tool | Changes data? | Purpose |
|---|---|---|
| `get_booking` | no | Look up a booking (reference + last name). |
| `check_refund_eligibility` | no | Quote cancellation fee and refund under the fare rules. |
| `quote_date_change` | no | Validate a new date and quote the change fee. |
| `cancel_booking` | yes, needs `approval_id` | Cancel and issue the refund. |
| `change_travel_date` | yes, needs `approval_id` | Move the booking and charge the change fee. |
| `get_audit_log` | no | Every approved action on a booking. |

Sample bookings created on first run: `TRV1001` Sharma, `TRV1002` Verma, `TRV1003` Iyer, `TRV1004` Khan, `TRV1005` Das. Inspect the server on its own:

```bash
npx @modelcontextprotocol/inspector python -m app.services.booking_mcp_server
```

## 🧰 Technology stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (supervisor, interrupts, checkpoints) |
| LLM | OpenAI via LangChain (`gpt-4o-mini` by default) |
| Tools | Model Context Protocol (`mcp` FastMCP server, `langchain-mcp-adapters` client) |
| State | Postgres (`langgraph-checkpoint-postgres`, `psycopg` pool), SQLite for bookings |
| Retrieval | Pinecone (session memory + policy namespace), OpenAI `text-embedding-3-small` |
| Search | Ateve web search API |
| Safety | NVIDIA NeMo Guardrails |
| API / UI | FastAPI, Uvicorn, Jinja2, JavaScript |
| Quality | pytest, labelled evaluation set, LangSmith tracing |
| Packaging | Docker (multi-stage), Docker Compose |

## 📁 Project structure

```text
├── app/
│   ├── agents.py                  # Supervisor, agents, approval nodes
│   ├── graph.py                   # LangGraph workflow and result handling
│   ├── main.py                    # FastAPI endpoints, tracing metadata, /health
│   ├── config.py
│   ├── services/
│   │   ├── booking_mcp_server.py  # MCP booking backend (FastMCP + SQLite)
│   │   ├── booking_tools.py       # MCP client used by the approval nodes
│   │   ├── policies.py            # Policy chunking, ingestion and retrieval
│   │   ├── store.py               # Postgres / in-memory sessions, approvals, checkpoints
│   │   ├── ateve.py               # Web search
│   │   ├── memory.py              # Pinecone session memory
│   │   └── safety.py              # NeMo Guardrails
│   ├── static/  templates/        # Chat UI
├── docs/policies/                 # Policy documents for RAG
├── evals/                         # Labelled dataset + evaluation runner
├── tests/                         # pytest suite
├── guardrails/                    # NeMo config and prompts
├── Dockerfile  docker-compose.yml  .env.example
└── requirements.txt  requirements-dev.txt
```

## 🚀 Getting started

### With Docker (app + Postgres)

```bash
cp .env.example .env        # add OPENAI_API_KEY, ATEVE_API_KEY, PINECONE_API_KEY
docker compose up --build
```

Open http://localhost:8000. Policies are ingested into Pinecone on first start.

### Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # fill in keys; leave DATABASE_URL empty for in-memory state
uvicorn app.main:app --reload
```

Re-ingest the policy documents after editing them:

```bash
python -m app.services.policies ingest
python -m app.services.policies search "refund on a saver fare"
```

## ✅ Tests and evaluation

```bash
pytest                                                   # offline: no API keys needed
TEST_DATABASE_URL=postgresql://travel:travel@localhost:5432/travel pytest tests/test_store.py   # + Postgres
python -m evals.run_eval                                 # routing + guardrails (needs OpenAI key)
python -m evals.run_eval --e2e --update-readme           # + end-to-end answers, writes the table above
```

Results are saved to `evals/results/latest.json` (every case, with misroutes listed) and `latest.md`.

## 🔭 Tracing

Set in `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=travel-support-agent
```

Each request appears as `travel-support-chat` or `travel-support-approval`, showing every agent, MCP tool and LLM call with token counts.

## 🔌 API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Chat UI; starts a session cookie. |
| POST | `/api/chat` | `{"question": "...", "compare": false}` |
| POST | `/api/approve` | `{"approved": true, "approval_id": "..."}` |
| GET | `/health` | Liveness and state backend (`postgres` or `memory`). |
| GET | `/docs` | Interactive API docs. |

## 💬 Try these

| Prompt | Path |
|---|---|
| What should I pack for a long-haul flight? | Support |
| Can I get a refund on a Saver fare 2 weeks before travel? | Booking, cites `[P1]` |
| Are there disruptions at Delhi airport today? | Research (Ateve) |
| Cancel booking TRV1004, last name Khan. | Quote → approve → cancelled over MCP |
| Move TRV1002 for Verma to 20 February 2027. | Quote ₹3,000 fee → approve → moved |
| Cancel my booking. | Asks for reference and last name |

## ⚠️ Limitations

- The booking backend is a mock: no real airline, hotel or payment system is connected, and the policies describe a fictional operator.
- Approvals have no reviewer login; anyone holding the session and approval id can approve.
- Conversation text is stored in Pinecone; add retention and deletion controls before real use.
- Guardrails and evaluations reduce risk but do not guarantee safety or accuracy.

## 🙏 Credits and license

Base template by [entbappy](https://github.com/entbappy/Travel-Tourism-Customer-Support-Multi-Agent-System). Web search by [Ateve](https://ateve.ai/). Distributed under the [Apache License 2.0](LICENSE).
