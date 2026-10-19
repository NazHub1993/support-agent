from support_agent.folder_loader import TraverseFolder
from support_agent.chunking import chunk_documents

def main():
    documents=TraverseFolder("data")
    chunks=chunk_documents(documents)

    print("Number of chunks:")
    print(len(chunks))

    print()
    print(chunks)


if __name__ == "__main__":
    main()
