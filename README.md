# 🌍 Travel Support Agent — End-to-End Multi-Agent AI System

> **Extended version.** Based on [entbappy's Travel & Tourism multi-agent template](https://github.com/entbappy/Travel-Tourism-Customer-Support-Multi-Agent-System) (Apache-2.0). Added in this fork:
> - **Booking MCP server** (`app/services/booking_mcp_server.py`): SQLite-backed mock booking backend exposed as MCP tools (`get_booking`, `check_refund_eligibility`, `cancel_booking`, `change_travel_date`, `get_audit_log`) with customer verification, fare-rule refund quotes, approval-gated writes, idempotent replays and an audit log.
> - **Production Dockerfile**: multi-stage build, non-root user, healthcheck.
>
> Run the MCP server: `python -m app.services.booking_mcp_server` · Inspect it: `npx @modelcontextprotocol/inspector python -m app.services.booking_mcp_server`
> Run with Docker: `docker build -t travel-support . && docker run --env-file .env -p 8000:8000 travel-support`


> Build an intelligent travel and tourism customer support application with LangGraph, **Ateve Web Search**, NVIDIA NeMo Guardrails, Pinecone Memory and Human-in-the-Loop (HITL).

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi) ![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-176B52) ![Ateve](https://img.shields.io/badge/Ateve-Web%20Search-2563EB) ![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)

## 🔎 Ateve — Web Search & Evidence Retrieval

**Explore Ateve and its web search services: [https://ateve.ai/](https://ateve.ai/).**

Ateve is the web search and evidence retrieval integration behind the Research Agent. It enables the application to look beyond the LLM's built-in knowledge and retrieve current travel information from the web.

[![Try Ateve](https://img.shields.io/badge/Try%20Ateve-ateve.ai-2563EB?style=for-the-badge)](https://ateve.ai/)

### Why Ateve?

- **Web search for AI agents:** Retrieve external information about visa rules, airline policies, travel disruptions and other changing facts.
- **Highlights:** Supply focused excerpts to the LLM rather than unnecessarily long documents.
- **Structured evidence:** Use extracted text, titles, URLs and publication dates when available.
- **Source-grounded answers:** Enable numbered citations and source links for users to verify information.
- **Token efficiency:** Compare actual reported LLM token usage for Highlights and full-text evidence within the application.

The integration is implemented in [`app/services/ateve.py`](app/services/ateve.py).

## 📖 Project overview

Travel Support Agent is a hands-on multi-agent application that routes customer requests to specialized workflows for general travel assistance, booking guidance, current information research and sensitive-action approval. It combines a browser-based chat interface with a FastAPI backend, LangGraph orchestration, OpenAI models, Pinecone semantic memory and NeMo input/output safety checks.

## ✨ Key features

| Feature | Description |
|---|---|
| Multi-agent orchestration | Supervisor routes requests to specialized LangGraph nodes. |
| **Ateve Web Search** | Retrieves current external evidence for research queries. |
| Highlights comparison | Optionally generates answers using compact and full-text evidence and reports token usage. |
| Pinecone memory | Retrieves relevant prior conversation turns within the current session. |
| NeMo Guardrails | Checks user inputs and generated responses against configured safety policies. |
| Human-in-the-Loop | Pauses sensitive requests for explicit approval or rejection. |
| Web interface | Chat UI built with Jinja2, JavaScript and CSS. |
| FastAPI | Provides chat and approval endpoints. |

## 🏗️ System architecture

![Multi-agent architecture](docs/Ateve%20Multi-Agent%20Travel%20Support%20Architecture.png)

```mermaid
flowchart TD
    U[User / Chat UI] --> F[FastAPI]
    F --> G[NeMo Input Guardrails]
    G -->|Blocked| X[Blocked response]
    G -->|Passed| M[Recall Pinecone memory]
    M --> S[LangGraph Supervisor]
    S --> A[Support Agent]
    S --> B[Booking Agent]
    S --> R[Research Agent]
    S --> H[Approval Node]
    R --> W[Ateve Web Search]
    W --> E[Highlights and source evidence]
    E --> L[Response Agent]
    A --> L
    B --> L
    L --> O[NeMo Output Guardrails]
    O -->|Blocked| X
    O -->|Passed| V[Save conversation to Pinecone]
    H --> D{Human decision}
    D -->|Approve or reject| C[Fixed confirmation]
    C --> V
    V --> Z[Final response]
```

### Agent responsibilities

| Agent / node | Responsibility |
|---|---|
| Supervisor | Classifies intent and selects the appropriate route. |
| Support | Provides general, timeless travel guidance. |
| Booking | Explains booking and cancellation procedures without executing transactions. |
| Research | Generates a search query, calls Ateve and prepares evidence. |
| Response | Synthesizes answers using OpenAI and available context. |
| Approval | Uses LangGraph interrupts to request a human decision. |

## 🔎 How Ateve works in this project

1. The supervisor identifies a request requiring current external information.
2. The Research Agent generates a search query, aiming for primary sources and excluding personal booking references and passport details.
3. The Ateve client sends an authenticated `POST /v1/search` request with up to five results, Highlights enabled and a text limit of 5,000 characters.
4. Returned evidence is formatted with numbered references, URLs, publication dates and excerpts where available.
5. The Response Agent uses the evidence to generate an answer. If search yields no results, it returns a verification warning rather than inventing current facts.
6. When comparison mode is enabled, the application generates a second answer from full-text evidence and reports both sets of usage metadata. Actual token savings vary by query.

Get started with Ateve: **https://ateve.ai/**

## 🧰 Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Agent orchestration | LangGraph |
| LLM | OpenAI via LangChain (`gpt-4o-mini` by default) |
| Search | **Ateve Web Search API** |
| Safety | NVIDIA NeMo Guardrails |
| Vector memory | Pinecone |
| Embeddings | OpenAI `text-embedding-3-small` |
| Backend | FastAPI, Uvicorn |
| Frontend | Jinja2, HTML, CSS, JavaScript |
| Deployment architecture (design) | Docker, GitHub Actions, Amazon ECR, Amazon EC2 |

## 📁 Project structure

```text
Travel-Tourism-Customer-Support-Multi-Agent-System/
├── app/
│   ├── agents.py           # Specialized agents and approval node
│   ├── config.py           # Environment and LLM configuration
│   ├── graph.py            # LangGraph workflow and result handling
│   ├── main.py             # FastAPI application and endpoints
│   ├── services/
│   │   ├── ateve.py        # Ateve search and evidence formatting
│   │   ├── memory.py       # Pinecone semantic memory
│   │   └── safety.py       # NeMo Guardrails integration
│   ├── static/             # JavaScript and CSS
│   └── templates/          # Chat interface
├── docs/                   # Architecture diagrams and documentation
├── guardrails/
│   ├── config.yml          # Guardrail model and flows
│   └── prompts.yml         # Safety prompts
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Getting started

### 1. Prerequisites

- Python 3.12 and pip (or Conda)
- OpenAI API key
- **Ateve API key** — visit [ateve.ai](https://ateve.ai/)
- Pinecone API key and access to a supported serverless region

### 2. Install dependencies

Download or clone this repository, then open a terminal in its root directory.

```bash
conda create -n project python=3.12 -y
conda activate project
pip install -r requirements.txt
```

Alternatively, create a virtual environment with `python -m venv .venv`, activate it for your operating system and install the same requirements.

### 3. Configure environment variables

Create a `.env` file in the project root using your own credentials:

```dotenv
OPENAI_API_KEY=your_openai_api_key
ATEVE_API_KEY=your_ateve_api_key
PINECONE_API_KEY=your_pinecone_api_key

OPENAI_MODEL=gpt-4o-mini
ATEVE_BASE_URL=https://api.ateve.ai
PINECONE_INDEX_NAME=travel-support-memory
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

The Pinecone index is initialized on startup if it does not exist. An existing index must be dense, 1,536-dimensional and use cosine similarity. The NeMo model is configured separately in `guardrails/config.yml`.

> Never commit or distribute your `.env` file or API credentials. API usage may incur provider charges.

### 4. Run the application

```bash
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## 💬 Example use cases

| Example prompt | Expected workflow |
|---|---|
| What should I pack for a long-haul flight? | Support |
| How do I change a hotel reservation? | Booking guidance |
| What are the current visa requirements for an Indian citizen visiting Japan? | Research with Ateve |
| What is the latest baggage policy for Emirates? | Research with Ateve |
| Cancel my flight reservation. | Human approval (simulation only) |

Try the Highlights comparison option with a research question to inspect the reported token usage.

## 🔌 API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Opens the chat interface and establishes a session cookie. |
| POST | `/api/chat` | Processes a question and optionally compares evidence modes. |
| POST | `/api/approve` | Resumes a pending approval workflow. |
| GET | `/docs` | FastAPI interactive API documentation. |

Chat request example (requires a session cookie from `GET /`):

```json
{"question": "What is the latest Emirates baggage policy?", "compare": true}
```

Approval request example (use the actual ID returned by the chat endpoint and the same session):

```json
{"approved": true, "approval_id": "returned_approval_id"}
```

## 🧠 Memory, safety and human oversight

Pinecone stores conversation text and embeddings in session-specific namespaces and retrieves up to four relevant matches for each request. NeMo Guardrails checks inputs and generated outputs, including the optional comparison answer. Fixed approval confirmations follow a separate path.

Sensitive actions such as refunds, cancellations, payments and booking modifications trigger a LangGraph interrupt. Approval resumes the workflow but **does not execute a real external transaction**. No airline, hotel or payment booking API is connected.

## ☁️ AWS CI/CD deployment architecture

![AWS deployment architecture](docs/Travel%20Support%20Agent%20AWS%20CI_CD%20Architecture.png)

The documented deployment design uses the following pipeline:

```text
Developer → GitHub → GitHub Actions → Docker image → Amazon ECR → Amazon EC2
```

The supplied source archive contains the architecture diagram, but not a Dockerfile or GitHub Actions workflow. Implement those deployment files, configure AWS IAM permissions and secret management, and validate the deployment before using this architecture in a live environment.

## ⚠️ Current limitations and production considerations

- This is an educational implementation; production readiness has not been established.
- Session tracking, pending approvals and LangGraph checkpoints are in process memory. Restarting the server loses this state; durable storage and authentication are needed for multi-user production deployments.
- Conversation text is stored in Pinecone. Avoid sensitive personal data and implement retention, deletion and privacy controls before public use.
- Search evidence may be incomplete or outdated; verify consequential travel information with official providers.
- Guardrails reduce risk but do not guarantee safety or factual accuracy.
- Add automated tests, monitoring, rate limiting, HTTPS and secure credential management before deploying publicly.

## 📚 Documentation

- [Project documentation](docs/Travel-Support-AI-Documentation.md)
- [Implementation order](docs/Travel-Support-AI-Implementation-Order.md)
- [Ateve](https://ateve.ai/)

## 🎥 Tutorial

**Build an End-to-End Multi-Agent System with NeMo Guardrails, Pinecone Memory, HITL & Ateve**

If this project helps you learn Agentic AI, consider starring the repository and sharing it with other developers.

## 📄 License

Distributed under the [Apache License 2.0](LICENSE).

---

**Explore [Ateve](https://ateve.ai/) for web search, Highlights, and evidence retrieval in AI applications.**
