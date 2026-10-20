from support_agent.chunking import chunk_documents
from support_agent.config import get_settings
settings=get_settings()

from support_agent.folder_loader import TraverseFolder
from support_agent.qdrant_store import client,ensure_collection,index_chunks
from support_agent.delete_qdrant import delete_collection

collection_name=settings.qdrant_collection

def main():
    answer=input(f"""This deletes collection: {collection_name} and rebuilds it.Press "YES" to continue:""")

    if answer != "YES":
        print("=====Rebuild Cancelled===")
        return

    #Remove the old data
    delete_collection(client,collection_name)

    #Traverse the entire data folder and collect the parsed documents
    documents=TraverseFolder("data")
    print(f"==========The documents are parsed=========: ",len(documents))


    #chunking of the documents
    chunks=chunk_documents(documents)
    print(f"=========The chunks are created========: ",len(chunks))


    #indexing the chunks in qdrant_cloud
    ensure_collection(collection_name)
    index_chunks(chunks)
    print("==================The indexed chunks are stored in Qdrant Cloud============")


    print("================Ingestion Pipeline Runned===================================")


if __name__=="__main__":
    main()