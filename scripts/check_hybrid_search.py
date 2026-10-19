from support_agent.config import get_settings
from support_agent.logging import configure_logging
from support_agent.hybrid_search import hybrid_search
from qdrant_client import models

def main():
    settings=get_settings()
    configure_logging(settings)

    query="What is the refund policy?"
    results=hybrid_search(query)

    print("Query:", query)
    print("Results:", len(results))

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", result["source"])
        print("Chunk ID:", result["chunk_id"])
        print("Score:", result["score"])
        print("Text:", result["text"][:300])


if __name__ == "__main__":
    main()
