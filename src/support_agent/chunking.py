from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

from support_agent.parsers import ParsedDocument
from support_agent.config import get_settings

settings=get_settings()

#defining the embedding_model
embedding_model=OpenAIEmbeddings(model="text-embedding-3-small",api_key=settings.openai_api_key.get_secret_value())

#defining the semantic chunker
chunker = SemanticChunker(
    embedding_model, breakpoint_threshold_type="percentile",)

def chunk_documents(docs:list[ParsedDocument])->list[dict]:
    """Split parsed documents into chunks"""

    chunks=[]
    for doc in docs:
        if not doc.text.strip():
            continue

        pieces=chunker.split_text(doc.text)

        for i,piece in enumerate(pieces):

            if not piece.strip():
                continue

            chunks.append({
                "source":doc.source,
                "source_type": doc.source_type,
                "chunk_id":i+1,
                "text":piece,
                "metadata": doc.metadata,
            })
        
    return chunks