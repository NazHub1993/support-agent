# Nova Retail Support Agent

A customer-support assistant for a fictional retailer, built as a **corrective RAG (CRAG)** pipeline on LangGraph. It answers from company documents, checks its own retrieval, retries with a rewritten query when the evidence is weak, and hands off to a human (support ticket plus Telegram alert) when it cannot answer.

It ships with a streaming chat UI (plain HTML, CSS and JS) served by a FastAPI backend.

## How it works

```
question
   │
   ▼
classify_intent ──► chitchat ──────────────► reply
   │          ├──► out_of_scope ───────────► polite decline
   │          └──► human_request ──┐
   ▼                               │
rewrite_query  ◄──────────┐        │
   ▼                      │ retry  │
retriever (hybrid)        │ (max 2)│
   ▼                      │        │
grader (per-chunk LLM) ───┤        │
   ▼ relevant chunks      │        │
generate ─────────────────┘        │
   │ full coverage                 ▼
   ▼                         collect_phone (graph interrupt)
 answer + sources                  ▼
                              escalate: Postgres ticket + Telegram alert
```

- **Hybrid retrieval:** Pinecone serverless with two indexes: dense embeddings (`text-embedding-3-small`) and sparse keyword vectors (Pinecone's hosted `pinecone-sparse-english-v0`). Both are queried and the rankings are fused with RRF (k=60).
- **Corrective loop:** every retrieved chunk is graded for relevance. No relevant chunks, or an answer that does not fully cover the question, triggers a query rewrite and another attempt, up to 2 retries.
- **Human-in-the-loop:** failures pause the graph with `interrupt()`, ask for a phone number, then create the ticket and send the alert.
- **Separate judge model:** generation uses `gpt-4o-mini`; evaluation uses `gpt-4o`, and the config refuses to start if they are the same.
- **Semantic chunking with a size cap:** a semantic splitter followed by a 1,500-character limit with small-chunk merging, so no chunk is huge or tiny.

## Evaluation

Measured with DeepEval (threshold 0.7) on 50 questions about a public-domain book (*A Short History of England*, Chesterton, 1917): 45 answerable (5 multi-hop) and 5 unanswerable. The book is used because it is a neutral corpus with known ground truth.

| | Baseline (recursive chunks) | Current (semantic chunks + tuned grader/generator) |
|---|---|---|
| Answerable questions answered | 37 / 45 | **44 / 45** |
| Unanswerable correctly escalated | 5 / 5 | 5 / 5 |
| Multi-hop with correct outcome | 3 / 5 | 5 / 5 |
| Faithfulness | 0.989 | 0.989 |
| Contextual recall | 0.932 | 0.977 |
| Contextual precision | 0.950 | 0.895 |
| Answer relevancy | 0.962 | 0.904 |
| Correctness vs reference | 0.719 | 0.736 |

Results moved by one or two cases between runs, so treat small differences as noise.

These results were measured when retrieval ran on Qdrant (BM25 sparse vectors). The vector store is now Pinecone with a learned sparse model, so re-run the evaluation before quoting them for the current version.

### Known limitations
- **Correctness is the weakest metric** (0.736): answers are faithful to the sources but sometimes incomplete.
- **Some retrieval misses** that no prompt change can fix. Next steps would be a reranker and a larger `top_k`.
- **Contextual precision dropped** after loosening the grader. A reranker would help ordering.
- The Nova golden set was not re-run after the latest prompt changes.
- `reranker_model` and the CRAG thresholds exist in the config but the pipeline does not use them yet.

## Run it

Requirements: Python 3.11+, an OpenAI key, a Pinecone API key (free Starter plan), a Postgres database, and a Telegram bot (use a test chat). The Pinecone indexes are created automatically on the first sync.

```bash
python -m venv .venv
.venv\Scripts\activate
cd backend
pip install -r requirements.txt
pip install -e .
copy .env.example .env      # then fill in your keys
```

All commands below run from `backend/`. Create the tickets table and index the documents in `backend/data/raw/public/`:

```bash
python scripts/reset/create_ticket_table.py
python scripts/new_arrival/sync_data.py     # type YES to (re)build the Pinecone namespace
```

Start the app and open http://localhost:8000:

```bash
python -m uvicorn server:api --port 8000
```

Command-line chat without the UI: `python scripts/check_workflow.py`. One question with step timings: `python scripts/ask.py "your question"` (add `--chunks` to see the retrieved text).

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Body `{session_id, message}`. Streams server-sent events: `step` (pipeline progress), then `answer` (text, sources) or `needs_phone`. |
| `POST /api/chat/resume` | Body `{session_id, phone}`. Resumes a paused handoff and streams the result. |
| `GET /api/health` | Status check. |

Sessions and chat history are held in memory, so they reset when the server restarts. Requests are limited to 20 per minute per client.

## Project layout

```
frontend/              index.html, style.css, app.js (served by the backend)
backend/
  server.py            FastAPI app (streaming + static frontend)
  src/support_agent/
    workflow/          LangGraph nodes, routing, prompts, state
    pinecone_store.py  Pinecone indexes: embed, upsert, delete
    hybrid_search.py   dense + sparse search fused with RRF
    chunking.py        semantic chunker with size limits
  scripts/             ingestion, sync and check scripts
  tests/eval/          golden datasets and DeepEval scripts
  data/, data_book/    source documents
  pyproject.toml, requirements.txt, .env
```

### Run the book evaluation

From `backend/`:

```bash
python scripts/book/ingest_book.py --chunker semantic
python tests/eval/book/eval_book.py --chunker semantic --tag full_sem
```

On Windows set `PYTHONUTF8=1` first; DeepEval's own runner crashes on cp1252 consoles, so the script calls its metrics directly.

## Notes
- The Nova documents were written for this project and are fictional.
- This is a portfolio demo. Do not enter real personal data, and put a spending cap on the OpenAI key before hosting it publicly.
