# CRAG Customer Support Agent

Corrective RAG support agent for a fictional retailer (Nova Retail). Built with LangGraph, Pinecone hybrid search and FastAPI.

**[Live demo](https://support-agent-wge6.onrender.com/)** (free tier: first load takes ~1 min)

![CRAG pipeline](docs/gifs/crag-pipeline.gif)

## Pipeline

```mermaid
flowchart TD
    Q[Question] --> C{Classify intent}
    C -->|chitchat| R1[Reply]
    C -->|out of scope| R2[Decline]
    C -->|support question| RW[Rewrite query]
    C -->|wants a human| P
    RW --> H[Hybrid search<br/>dense + sparse, RRF]
    H --> G{Grade chunks}
    G -->|relevant| GEN[Generate answer]
    G -->|none relevant| RT{Retries left?}
    GEN -->|full coverage| A[Answer + sources]
    GEN -->|partial| RT
    RT -->|yes, max 2| RW
    RT -->|no| P[Ask phone number<br/>LangGraph interrupt]
    P --> T[Postgres ticket + Telegram alert]
```

## Features

| Feature | How |
|---|---|
| Corrective RAG | LLM grades every chunk, rewrites the query, retries up to 2 times |
| Hybrid search | Pinecone dense (`text-embedding-3-small`) + sparse (`pinecone-sparse-english-v0`), fused with RRF (k=60) |
| Human handoff | `interrupt()` pauses the graph, collects a phone number, opens a ticket, alerts Telegram |
| Scope guardrail | Intent classifier declines off-topic requests before retrieval |
| Conversation memory | Follow-ups are rewritten with chat history |
| Incremental ingestion | SHA-256 file hashes; only changed files are re-chunked and re-indexed |
| Streaming API | FastAPI + Server-Sent Events, 20 requests/min per IP |

| Hybrid search | Human handoff |
|---|---|
| ![Hybrid search](docs/gifs/hybrid-search.gif) | ![Human handoff](docs/gifs/human-handoff.gif) |
| **Scope guardrail** | **Conversation memory** |
| ![Guardrail](docs/gifs/guardrail.gif) | ![Memory](docs/gifs/memory.gif) |

## Evaluation

DeepEval, GPT-4o judge, 101-question golden set (89 answer, 6 escalate, 4 decline, 2 chitchat).

| Metric | Score |
|---|---|
| Correct outcome | 97 / 101 |
| Faithfulness | 0.981 |
| Contextual recall | 0.957 |
| Contextual precision | 0.849 |
| Correctness | 0.806 |
| Answer relevancy | 0.803 |

Weakest: answer relevancy. Answers include neighbouring facts from the same chunk.

## Run locally

Needs: Python 3.11+, OpenAI key, Pinecone key, Postgres, Telegram bot.

```bash
python -m venv .venv && .venv\Scripts\activate
cd backend
pip install -r requirements.txt && pip install -e .
copy .env.example .env                      # fill in keys
python scripts/reset/create_ticket_table.py
python scripts/new_arrival/sync_data.py     # index documents into Pinecone
python -m uvicorn server:api --port 8000    # http://localhost:8000
```

One question from the CLI: `python scripts/ask.py "your question" --chunks`

## Docker

```bash
docker build -t crag-project .
docker run --env-file backend/.env -p 8000:8000 crag-project
```

## Deploy (Render)

1. New Web Service → connect this repo → runtime **Docker**.
2. Add the `.env` keys as environment variables, plus `PORT=8000`.
3. Health check path: `/api/health`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{session_id, message}` → SSE: `step`, then `answer` or `needs_phone` |
| `POST /api/chat/resume` | `{session_id, phone}` → resumes the handoff |
| `GET /api/health` | Status |

## Layout

```
frontend/                 chat UI (HTML, CSS, JS)
backend/
  server.py               FastAPI app
  src/support_agent/
    workflow/             LangGraph nodes, routing, prompts
    pinecone_store.py     embed, upsert, delete
    hybrid_search.py      dense + sparse search, RRF
  scripts/                ingestion and checks
  tests/eval/             golden set, DeepEval scripts
Dockerfile
```

Nova Retail documents are fictional. Portfolio demo: do not enter real personal data.
