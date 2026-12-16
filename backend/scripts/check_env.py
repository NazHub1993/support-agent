import os

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient 
from langsmith import Client

load_dotenv()

def main():

    try:
        OpenAI().embeddings.create(
           model="text-embedding-3-small",
           input="hello" 
        )
        print("OK-OpenAI")
    except Exception as e:
        print("FAIL-OpenAI")

    try:
        qdrant=QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY")
        )
        qdrant.get_collections()
        print("OK-Qdrant")
    except Exception as e:
        print("FAIL-Qdrant")

    try:
        Client().list_projects(limit=1)
        print("OK-Langsmith")
    except Exception as e:
        print("FAIL-Langsmith")

if __name__ == "__main__":
    main()