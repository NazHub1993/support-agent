"""Ask the support agent one question and see exactly what the workflow does.

Run from project/backend/ with the venv active:
    python scripts/ask.py "What are your store opening hours?"
    python scripts/ask.py "Can I return opened earbuds?" --chunks     # also print the chunks used
    python scripts/ask.py "Connect me to a human" --phone 5551234567  # really create the ticket

Prints each graph node as it finishes (with timing), then the outcome: the answer with its
sources, or the handoff prompt. If the graph pauses for a phone number, it stops there unless
--phone is given, so no real ticket or Telegram alert is created by accident.
Exit code: 0 answered, 2 paused for handoff, 1 error.
"""
import argparse
import sys
import time
import traceback
import uuid

from langgraph.types import Command

from support_agent.config import get_settings
from support_agent.observability import setup_tracing
from support_agent.workflow.graph import app as graph


def stream(graph_input, config: dict) -> None:
    """Run the graph, printing each node as it finishes."""
    start = time.perf_counter()
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        for node in update:
            if node != "__interrupt__":
                print(f"  [{time.perf_counter() - start:5.1f}s] {node}")


def print_result(values: dict, show_chunks: bool) -> None:
    print("\n--- Answer ---")
    print(values.get("answer", "(no answer produced)"))

    print("\n--- Details ---")
    print(f"intent:   {values.get('intent')}")
    print(f"coverage: {values.get('coverage')}")
    print(f"retries:  {values.get('retry_count', 0)}")
    chunks = values.get("relevant_chunks") or []
    print(f"relevant chunks: {len(chunks)}")

    sources = values.get("sources") or []
    if sources:
        print("\n--- Sources ---")
        for source in sources:
            print(f"- {source}")

    if show_chunks and chunks:
        print("\n--- Chunks used ---")
        for i, chunk in enumerate(chunks, 1):
            print(f"\n[{i}] {chunk.get('source', '?')}")
            print(chunk.get("text", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the support agent one question.")
    parser.add_argument("question", nargs="+", help="your question (quotes optional)")
    parser.add_argument("--chunks", action="store_true", help="print the text of the chunks used")
    parser.add_argument("--phone", help="if the agent asks for a phone number, resume with this "
                                        "(creates a REAL ticket and Telegram alert)")
    args = parser.parse_args()
    question = " ".join(args.question).strip()

    setup_tracing(get_settings())
    config = {"configurable": {"thread_id": f"ask-{uuid.uuid4()}"}, "tags": ["ask-script"]}
    initial_state = {"question": question, "chat_history": [], "retry_count": 0}

    print(f"Question: {question}\n")
    try:
        stream(initial_state, config)

        state = graph.get_state(config)
        if state.next:  # paused at collect_phone
            prompt = state.tasks[0].interrupts[0].value
            print(f"\n--- Handoff ---\nThe agent could not answer and asks: {prompt}")
            if not args.phone:
                print("Stopped here, no ticket created. Add --phone <number> to continue.")
                return 2
            print(f"Resuming with phone {args.phone} ...")
            stream(Command(resume=args.phone), config)
            state = graph.get_state(config)

        print_result(state.values, args.chunks)
        return 0

    except Exception as exc:
        traceback.print_exc()
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "pinecone" in type(exc).__module__:
            print("Pinecone failed: check PINECONE_API_KEY in backend/.env and that the indexes "
                  "exist (run scripts/new_arrival/sync_data.py once).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
