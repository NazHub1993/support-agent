import os

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone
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
        Pinecone(api_key=os.getenv("PINECONE_API_KEY")).list_indexes()
        print("OK-Pinecone")
    except Exception as e:
        print("FAIL-Pinecone")

    try:
        Client().list_projects(limit=1)
        print("OK-Langsmith")
    except Exception as e:
        print("FAIL-Langsmith")

if __name__ == "__main__":
    main()