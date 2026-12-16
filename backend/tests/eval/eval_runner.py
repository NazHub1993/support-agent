import uuid

from support_agent.config import get_settings
from support_agent.observability import setup_tracing

setup_tracing(get_settings())
from support_agent.workflow.graph import app  # noqa: E402


def run_case(question: str, chat_history: list[dict] | None = None) -> dict:
    thread_id = f"eval-{uuid.uuid4()}"
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "tags": ["eval"],                      # filter these out in LangSmith
    }
    result = app.invoke(
        {"question": question, "chat_history": chat_history or [], "retry_count": 0},
        config,
    )

    if "__interrupt__" in result:
        outcome = "escalate"
    elif result.get("intent") == "chitchat":
        outcome = "chitchat"
    elif result.get("intent") == "out_of_scope":            # routed to the decline node
        outcome = "decline"
    else:
        outcome = "answer"

    blocks = result.get("relevant_chunks") or []
    return {
        "outcome": outcome,
        "answer": result.get("answer", ""),
        # what the generator actually saw
        "contexts": [b["text"] for b in blocks],
        "coverage": result.get("coverage"),
    }
