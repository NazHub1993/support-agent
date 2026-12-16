from support_agent.chunking import chunk_documents
from support_agent.config import get_settings
settings=get_settings()

from support_agent.folder_loader import TraverseFolder
from support_agent.pinecone_store import count,delete_namespace,ensure_indexes,index_chunks

namespace=settings.pinecone_namespace

def main():
    answer=input(f"""This deletes Pinecone namespace: {namespace} and rebuilds it.Press "YES" to continue:""")

    if answer != "YES":
        print("=====Rebuild Cancelled===")
        return

    #Create the indexes if needed, then remove the old data
    ensure_indexes()
    delete_namespace(namespace)

    #Traverse the entire data folder and collect the parsed documents
    documents=TraverseFolder("data")
    print(f"==========The documents are parsed=========: ",len(documents))


    #chunking of the documents
    chunks=chunk_documents(documents)
    print(f"=========The chunks are created========: ",len(chunks))


    #indexing the chunks in Pinecone (dense + sparse indexes)
    index_chunks(chunks)
    print(f"==================Indexed into Pinecone: {count(namespace)} chunks============")


    print("================Ingestion Pipeline Runned===================================")


if __name__=="__main__":
    main()