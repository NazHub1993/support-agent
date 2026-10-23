"""FastAPI backend: streams the CRAG workflow to the browser and serves the frontend.

Run from support-agent/:
    .venv\\Scripts\\python.exe -m uvicorn support_agent.server:api --port 8000
"""
import json
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from support_agent.config import get_settings
from support_agent.observability import setup_tracing
from support_agent.workflow.graph import app as graph

setup_tracing(get_settings())

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
HISTORY_TURNS = 10        # messages kept per session (same as the CLI)
RATE_LIMIT = 20           # requests per client per window
RATE_WINDOW = 60          # seconds

api = FastAPI(title="Nova Retail Support Agent")

# session_id -> chat history; session_id -> thread_id waiting for a phone number.
# In-memory only, which is fine for a demo (lost on restart).
histories: dict[str, list[dict]] = {}
pending: dict[str, dict] = {}
hits: dict[str, deque] = defaultdict(deque)

STEP_LABELS = {
    "classify_intent": "Understanding your question",
    "rewrite_query": "Rewriting the query",
    "retriever": "Searching the knowledge base",
    "grader": "Checking which passages are relevant",
    "generate": "Writing the answer",
    "chitchat_reply": "Replying",
    "decline": "Checking scope",
    "collect_phone": "Preparing a handoff to our team",
    "escalate": "Creating a support ticket",
}


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=1000)


class ResumeRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    phone: str = Field(max_length=40)


def check_rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.time()
    window = hits[client]
    while window and now - window[0] > RATE_WINDOW:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    window.append(now)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def run_graph(session_id: str, graph_input, config: dict, question: str | None):
    """Stream graph progress as SSE events, then the outcome (answer or phone prompt)."""
    try:
        for chunk in graph.stream(graph_input, config, stream_mode="updates"):
            for node in chunk:
                if node == "__interrupt__":
                    continue
                yield sse("step", {"node": node, "label": STEP_LABELS.get(node, node)})

        state = graph.get_state(config)
        if state.next:  # paused at collect_phone
            prompt = state.tasks[0].interrupts[0].value
            pending[session_id] = {"config": config, "question": question}
            yield sse("needs_phone", {"prompt": prompt})
            return

        values = state.values
        answer = values.get("answer", "Sorry, I could not produce an answer.")
        history = histories.setdefault(session_id, [])
        if question is None:  # resumed turn: question was stored when it paused
            question = pending.get(session_id, {}).get("question", "")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        histories[session_id] = history[-HISTORY_TURNS:]
        pending.pop(session_id, None)

        yield sse("answer", {
            "answer": answer,
            "sources": values.get("sources", []),
            "intent": values.get("intent"),
            "retries": values.get("retry_count", 0),
        })
    except Exception:
        yield sse("error", {"message": "Something went wrong on our side. Please try again."})


@api.get("/api/health")
def health():
    return {"status": "ok"}


@api.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    check_rate_limit(request)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = {
        "question": body.message.strip(),
        "chat_history": histories.get(body.session_id, []),
        "retry_count": 0,
    }
    pending.pop(body.session_id, None)
    return StreamingResponse(
        run_graph(body.session_id, state, config, body.message.strip()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api.post("/api/chat/resume")
def resume(body: ResumeRequest, request: Request):
    check_rate_limit(request)
    waiting = pending.get(body.session_id)
    if not waiting:
        raise HTTPException(409, "Nothing is waiting for a phone number.")
    return StreamingResponse(
        run_graph(body.session_id, Command(resume=body.phone), waiting["config"], None),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Mounted last so /api/* routes win.
if FRONTEND_DIR.exists():
    api.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
