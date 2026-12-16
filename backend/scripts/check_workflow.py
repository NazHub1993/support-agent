
from pprint import pprint
import uuid

from support_agent.workflow.graph import app
from langgraph.types import Command

from support_agent.config import get_settings
from support_agent.observability import setup_tracing

setup_tracing(get_settings())


def ask(
    question: str,
    chat_history: list[dict] | None = None,
) -> dict:
    """Run one question through the workflow and return the final state."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "question": question,
        "chat_history": chat_history or [],
        "retry_count": 0,
    }

    result=app.invoke(initial_state,config)
    # If the graph paused at collect_phone, show its question and resume with the answer
    while "__interrupt__" in result:
        prompt = result["__interrupt__"][0].value
        reply = input(f"\n{prompt} ")
        result = app.invoke(Command(resume=reply), config)

    return result


if __name__ == "__main__":
   chat_history = []  # created once, lives for the whole session

   while True:
        question = input("\nAsk a support question (or type 'exit'): ").strip()

        if question.lower() == "exit":
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            result = ask(question, chat_history)

            print("\n--- Final Answer ---")
            print(result.get("answer", "No answer was produced."))

            print("\n--- Intent ---")
            print(result.get("intent"))

            print("\n--- Sources ---")
            pprint(result.get("sources", []))

            print("\n--- Retry Count ---")
            print(result.get("retry_count", 0))

            # print("\n--- Refiner Debug ---")
            # before_list = result.get("relevant_chunks", [])
            # after_list = result.get("refined_context_blocks", [])
            # print("chunks before:", len(before_list),
            #       "| after:", len(after_list))
            # for before, after in zip(before_list, after_list):
            #     print("SOURCE:", before["source"])
            #     print("BEFORE:", before["text"])
            #     print("AFTER: ", after["text"], "\n")


            # Save this turn AFTER the call, so the next question can see it
            chat_history.append({"role": "user", "content": question})
            chat_history.append(
                {"role": "assistant", "content": result.get("answer")})
            chat_history = chat_history[-10:]  # keep only the last 5 turns

        except Exception:
            import traceback
            traceback.print_exc()
