from support_agent.folder_loader import TraverseFolder
from support_agent.chunking import chunk_documents
from support_agent.pinecone_store import count,ensure_indexes,index_chunks

from support_agent.config import get_settings
settings=get_settings()
namespace=settings.pinecone_namespace

def main():
    documents=TraverseFolder("data")
    chunks=chunk_documents(documents)

    print(f"Length of documents: {len(documents)}")
    print(f"Length of chunks: {len(chunks)}")

    ensure_indexes()
    index_chunks(chunks)

    # Pinecone counts are eventually consistent: a fresh upsert can take a few seconds to show
    print(f"Total indexed chunks {count(namespace)}")


if __name__=="__main__":
    main()
