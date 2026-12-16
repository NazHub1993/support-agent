# CRAG Customer Support: project context (handoff, 2026-10-23)

Paste or point a new session at this file to continue. Working dir: `D:\CRAG_Customer_Support\project\backend` (Windows, venv at `..\.venv`, Python 3.13).

## 1. What the project is
Nova Retail customer-support agent: corrective-RAG pipeline on LangGraph.
- **Stack:** Pinecone hybrid search (dense index `text-embedding-3-small` + sparse index `pinecone-sparse-english-v0`, client-side RRF k=60; was Qdrant Cloud until 2026-12-15), `gpt-4o-mini` generator (`llm_model`), `gpt-4o` judge (`judge_model`, must differ from generator), DeepEval, optional LangSmith tracing, Postgres tickets (`database_url`), Telegram alerts.
- **Graph** (`src/support_agent/workflow/graph.py`): classify_intent -> rewrite_query -> retriever (top_k=5, prefetch 10) -> grader (per-chunk LLM relevance) -> generate. Routing in `routing.py`, `MAX_RETRIES=2`. Failure paths end at `collect_phone`, which calls `interrupt()`, then `escalate` (ticket + Telegram). Evals stop at the interrupt, so no tickets or Telegram messages are created.
- **Config** in `config.py` / `.env`. `reranker_model` and CRAG thresholds exist in config but are NOT used by the pipeline.
- **Namespace** comes from `PINECONE_NAMESPACE` (default `nova_support_docs`). `hybrid_search` and `index_chunks` both read `settings.pinecone_namespace`, so set the env var BEFORE importing `support_agent.config` to target another corpus (the book scripts do this). Indexes: `nova-dense` (1536, cosine) and `nova-sparse` (dotproduct), aws us-east-1, created by `ensure_indexes()`. Chunk ids are `<sha256(source)[:16]>#<uuid5>`, so `delete_source()` finds a file's chunks by id prefix.

## 2. Vector store (Pinecone namespaces)
The Qdrant Cloud cluster was deleted (free tier, inactivity) and new free Qdrant clusters need a card, so the store moved to Pinecone on 2026-12-15. Every namespace starts empty:
| Namespace | How to build |
|---|---|
| `nova_support_docs` | `python scripts/new_arrival/sync_data.py`, type YES (no `ingest_state.json`, so it does a full rebuild; the old state is kept as `ingest_state.old.json`). |
| `history_book_chesterton_semantic` | `python scripts/book/ingest_book.py --chunker semantic` (main book corpus, was 395 chunks). |
| `history_book_chesterton_recursive` | `python scripts/book/ingest_book.py --chunker recursive` (baseline, was 452 chunks). |
The README eval numbers were measured on Qdrant + BM25; re-run before quoting them for the Pinecone version.

## 3. Code changes made this session
- `src/support_agent/chunking.py`: SemanticChunker now uses `breakpoint_threshold_amount=90`, then `enforce_chunk_size()` (max 1,500 chars via RecursiveCharacterTextSplitter with 150 overlap; merges neighbours under 200 chars). Book chunk sizes went from 1 / 115 median / 37,590 max to 157 / 913 / 1,498.
- `workflow/prompts.py`: grader prompt loosened ("any fact that answers part of the question; when in doubt, relevant"). Generator prompt: combine all excerpts, tolerate OCR typos, `none` only if nothing answers, include every key fact.
- `workflow/state.py`: `Answer.answer` description changed from max 3 sentences to up to 5 sentences covering every key fact.
- `workflow/nodes.py`: grader uses `grader_chain.batch(...)` (parallel); generation context is labelled `[Excerpt N]`.
- `scripts/new_arrival/sync_data.py`: fixed `chunk_documents([document])` crash; state keyed by full resolved path (chunk `source` payload is the full path, so deletes now match); refuses to wipe the collection when run non-interactively.
- `scripts/new_arrival/run_nightly_sync.bat`: wrapper for the scheduler (cd to project\backend, UTF-8, logs to `logs\sync_data.log`). **Windows task NOT created yet.**
- `scripts/book/ingest_book.py`: ingests the book into its own collection (`--chunker recursive|semantic`, `--preview`, `--dump`). Cleans the PDF: strips running headers and publisher ads, de-hyphenates, drops replacement chars, keeps PDF pages 13 to 253 only.
- `tests/eval/book/eval_book.py`: RAG-only eval (starts at rewrite_query, skips the Nova-specific classifier). Metrics via DeepEval called directly (`a_measure`) because DeepEval's `evaluate()` crashes on Windows cp1252 console (emoji). Options: `--chunker`, `--tag`, `--ids`, `--limit`, `--no-metrics`, `--from-checkpoint`. Writes `book_rows_checkpoint*.json` before scoring and `book_results*.json` at the end.
- New Nova data in `data/raw/public/`: `shipping_policy.txt`, `product_care_and_troubleshooting.txt`, `warranty_claims_guide.txt`, `orders_payments_account_faq.txt`, `store_locations.html`, `nova_rewards_terms.docx` (plus the original `faq_customers.txt`, `product_catalog.html`, `return_policy.pdf`). Authored by Claude to be consistent with existing facts. **Not ingested yet and no golden questions cover them.**

## 4. Datasets
- `tests/eval/golden_dataset.json`: 60 Nova cases (43 answer, 7 unknown-escalate, 3 human, 4 inject-decline, plus 3 more unknowns).
- `tests/eval/golden/golden1..5.json`: ~10-case splits. **`golden4.json` is byte-identical to `golden3.json`** (probably a mistake).
- `tests/eval/golden/golden_master.json`: golden1 to 3 merged, 30 cases, answer cases only. `test_rag_quality.py` still points at `golden2.json` (change line 18 to use the master if wanted).
- `tests/eval/book/book_golden.json`: **50 book questions** (single-hop by section, 5 multi-hop, 5 unanswerable), generated by subagents; every evidence quote machine-verified in the book text. Book: Chesterton, *A Short History of England* (1917), `data_book/chesterton_short_history_of_england.pdf` (from archive.org `shorthistoryofen00chesuoft`, ~22 MB).

## 5. Results (book only, DeepEval, threshold 0.7)
| | Baseline (recursive chunks, old grader/gen) | Current (fixed semantic + new grader/gen) |
|---|---|---|
| Answerable answered | 37/45 | **44/45** (only s2-5 wrongly escalated) |
| Unanswerable escalated | 5/5 | 5/5 |
| Multi-hop correct outcome | 3/5 | 5/5 |
| Faithfulness | 0.989 | 0.989 |
| Contextual Recall | 0.932 | 0.977 |
| Contextual Precision | 0.950 | 0.895 |
| Answer Relevancy | 0.962 | 0.904 |
| Correctness vs reference | 0.719 (78% pass) | 0.736 (68% pass) |
| Evidence retrieved / kept after grader | 86% / 76% | 80% / 80% |

Files: `tests/eval/book/book_results_baseline.json`, `book_results_full_sem.json` (current, per-case rows). Also `book_results_fail_rec.json` / `fail_sem.json` (re-runs of the 19 baseline-problem cases only).
Nova eval earlier (old pipeline, 10 cases): 8/10 passed, Faithfulness and Relevancy 1.0, two retrieval failures (Recall 0.5 and 0.0).

## 6. Known issues / open items
1. **Correctness is the weak metric** (14 cases under 0.7): answers faithful but incomplete. Worst: s5-8 (0.2, retrieval miss), s4-7 (0.4).
2. **Retrieval misses** (s2-5, s5-8, s2-4): no grader/prompt change can recover them. Ideas: reranker (config already names `BAAI/bge-reranker-base`), larger top_k/prefetch (10 to 20-30, rerank to 4-5), page/section metadata in chunks.
3. **Contextual Precision dipped** (looser grader lets more chunks in); a reranker would help ordering.
4. **Not re-tested after the grader/generator change:** the Nova golden set (prompts are shared with the Nova agent) and escalate/decline behaviour on Nova. The 5 book unanswerable cases did pass 5/5.
5. **Source-doc conflicts:** FAQ says replacement filters for the *Glow Lamp* are non-returnable, `return_policy.pdf` says *Air Purifier* filters; golden `refund-9` assumes the lamp. Earbuds: FAQ says opened earbuds non-returnable, PDF adds "unless defective". Needs a human decision.
6. Run-to-run noise: results moved by 1 to 2 cases between runs; treat tiny differences as noise.
7. `index_chunks` now uses batch_size 32 (the batch-5 limit was a Qdrant Cloud write timeout). Pinecone vector counts are eventually consistent, so `count()` can lag a few seconds after an upsert.
8. DeepEval `evaluate()` crashes on Windows consoles (cp1252 + rich emoji); use the direct-metric approach in `eval_book.py`.

## 7. Next steps (suggested order)
1. Run once by hand, type YES: `python scripts/new_arrival/sync_data.py` (rebuilds `nova_support_docs` with all 9 files using the fixed chunker and creates `ingest_state.json`).
2. Create the nightly task (PowerShell):
   `Register-ScheduledTask -TaskName "NovaRetailDataSync" -Action (New-ScheduledTaskAction -Execute "D:\CRAG_Customer_Support\project\backend\scripts\new_arrival\run_nightly_sync.bat" -WorkingDirectory "D:\CRAG_Customer_Support\project\backend") -Trigger (New-ScheduledTaskTrigger -Daily -At 2:00AM) -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1))`
3. Write golden questions for the 6 new Nova files (about 40, with cross-document and unanswerable cases) and re-run the Nova eval to check for regressions from the prompt changes.
4. Add a reranker + larger top_k and re-test the 19 problem book cases, then the full 50.
5. Resolve the filter/earbuds conflicts and the duplicate `golden4.json`.
6. (Done: the junk `history_book_chesterton` collection went with the deleted Qdrant cluster.)

## 8. Handy commands (from `project/backend/`)
```
# full book eval (semantic collection), ~10-15 min incl. scoring
set PYTHONUTF8=1 && .venv\Scripts\python.exe -I tests\eval\book\eval_book.py --chunker semantic --tag full_sem
# only some cases
... eval_book.py --chunker semantic --tag x --ids s2-5,s5-8,mh-3
# re-score a saved run without re-running cases
... eval_book.py --chunker semantic --tag full_sem --from-checkpoint
# re-ingest the book
.venv\Scripts\python.exe -I scripts\book\ingest_book.py --chunker semantic
```
Use `python -I` for scripts touching downloaded/untrusted files; the scripts add `src/` to `sys.path` themselves.

## Layout (2026-12-14)
Backend code moved to `backend/` (src, scripts, tests, data, data_book, pyproject, .env); `frontend/` and `.venv/` stay at the project root. Paths in this file are relative to `backend/` unless they start with `frontend/`. Run all commands from `backend/`. `ingest_state.json` still holds old `support-agent\...` absolute paths, so the next `sync_data.py` run treats every file as new. The FastAPI app is `backend/server.py` (not inside the package); start it from `backend/` with `python -m uvicorn server:api --port 8000`.
