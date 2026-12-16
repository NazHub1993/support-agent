"""FastAPI backend: streams the CRAG workflow to the browser and serves the frontend.

Run from project/backend/:
    ..\\.venv\\Scripts\\python.exe -m uvicorn server:api --port 8000

Endpoints
    POST /api/chat         ask a question; streams `step` events, then `answer` or `needs_phone`
    POST /api/chat/resume  send the phone number for a paused handoff; streams the result
    GET  /api/health       status check
    /                      the static frontend (project/frontend)
"""
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator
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
logger = logging.getLogger("support_agent.server")


# --- Settings -------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"   # project/frontend
HISTORY_TURNS = 10        # messages kept per session (same as the CLI)
RATE_LIMIT = 20           # requests per client per window
RATE_WINDOW = 60          # seconds

# Progress text shown in the UI for each graph node.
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


# --- In-memory state (a demo: everything is lost on restart) ---------------

histories: dict[str, list[dict]] = {}              # session_id -> recent chat messages
pending: dict[str, dict] = {}                      # session_id -> paused run waiting for a phone
request_times: dict[str, deque] = defaultdict(deque)   # client IP -> recent request timestamps


# --- Request bodies -------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=1000)


class ResumeRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    phone: str = Field(max_length=40)


# --- Helpers --------------------------------------------------------------

def check_rate_limit(request: Request) -> None:
    """Allow RATE_LIMIT requests per client in any RATE_WINDOW seconds; raise 429 beyond that."""
    client = request.client.host if request.client else "unknown"
    now = time.time()
    recent = request_times[client]

    while recent and now - recent[0] > RATE_WINDOW:
        recent.popleft()
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    recent.append(now)


def sse(event: str, data: dict) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def event_stream(events: Iterator[str]) -> StreamingResponse:
    """Wrap an SSE generator in a response that proxies will not buffer."""
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def save_turn(session_id: str, question: str, answer: str) -> None:
    """Add a question and answer to the session history, keeping the latest HISTORY_TURNS messages."""
    history = histories.setdefault(session_id, [])
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    histories[session_id] = history[-HISTORY_TURNS:]


# --- Running the graph ----------------------------------------------------

def run_graph(session_id: str, graph_input, config: dict, question: str | None) -> Iterator[str]:
    """Run the workflow and yield SSE events.

    `graph_input` is the starting state for a new question, or `Command(resume=phone)`
    to continue a run that paused for a phone number. `question` is None when resuming;
    the original question is then read from `pending`.

    Yields `step` events while nodes run, then exactly one of:
      needs_phone  the graph paused at collect_phone
      answer       the graph finished
      error        something failed
    """
    try:
        # 1. Report progress as each node finishes.
        for update in graph.stream(graph_input, config, stream_mode="updates"):
            for node in update:
                if node != "__interrupt__":
                    yield sse("step", {"node": node, "label": STEP_LABELS.get(node, node)})

        state = graph.get_state(config)

        # 2. Paused at collect_phone: remember the run and ask for a phone number.
        if state.next:
            pending[session_id] = {"config": config, "question": question}
            prompt = state.tasks[0].interrupts[0].value
            yield sse("needs_phone", {"prompt": prompt})
            return

        # 3. Finished: store the turn and send the answer.
        values = state.values
        answer = values.get("answer", "Sorry, I could not produce an answer.")
        if question is None:
            question = pending.get(session_id, {}).get("question", "")
        save_turn(session_id, question, answer)
        pending.pop(session_id, None)

        yield sse("answer", {
            "answer": answer,
            "sources": values.get("sources", []),
            "intent": values.get("intent"),
            "retries": values.get("retry_count", 0),
        })
    except Exception:
        # Full traceback goes to the server console; the user only sees a friendly message.
        logger.exception("Graph run failed (session %s)", session_id)
        yield sse("error", {"message": "Something went wrong on our side. Please try again."})


# --- Routes ---------------------------------------------------------------

api = FastAPI(title="Nova Retail Support Agent")


@api.get("/api/health")
def health():
    return {"status": "ok"}


@api.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    """Start a new run for the question. Any paused handoff for this session is dropped."""
    check_rate_limit(request)
    question = body.message.strip()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "question": question,
        "chat_history": histories.get(body.session_id, []),
        "retry_count": 0,
    }
    pending.pop(body.session_id, None)
    return event_stream(run_graph(body.session_id, initial_state, config, question))


@api.post("/api/chat/resume")
def resume(body: ResumeRequest, request: Request):
    """Continue the paused run for this session with the phone number the user gave."""
    check_rate_limit(request)
    waiting = pending.get(body.session_id)
    if not waiting:
        raise HTTPException(409, "Nothing is waiting for a phone number.")
    return event_stream(
        run_graph(body.session_id, Command(resume=body.phone), waiting["config"], None)
    )


# Mounted last so the /api/* routes take priority.
if FRONTEND_DIR.exists():
    api.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
