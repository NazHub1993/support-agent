from support_agent.folder_loader import TraverseFolder
from support_agent.chunking import chunk_documents
from support_agent.qdrant_store import (client,ensure_collection,index_chunks)

from support_agent.config import get_settings
settings=get_settings()
collection_name=settings.qdrant_collection

def main():
    documents=TraverseFolder("data")
    chunks=chunk_documents(documents)

    print(f"Length of documents: {len(documents)}")
    print(f"Length of chunks: {len(chunks)}")

    ensure_collection(collection_name)
    index_chunks(chunks)

    result=client.count(collection_name,exact=True)
    print(f"Total indexed points {result.count}")


if __name__=="__main__":
    main()
