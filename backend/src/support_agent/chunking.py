from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from support_agent.parsers import ParsedDocument
from support_agent.config import get_settings

settings=get_settings()

# Chunk size limits (characters). Semantic breakpoints decide WHERE to cut;
# these limits stop the percentile rule from producing huge or tiny chunks.
MAX_CHUNK_CHARS = 1500
MIN_CHUNK_CHARS = 200

#defining the embedding_model
embedding_model=OpenAIEmbeddings(model="text-embedding-3-small",api_key=settings.openai_api_key.get_secret_value())

#defining the semantic chunker
chunker = SemanticChunker(
    embedding_model, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=90)

# fallback for pieces the semantic chunker left too large: cut on paragraph, line,
# sentence, then word boundaries
size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHUNK_CHARS,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def enforce_chunk_size(pieces: list[str]) -> list[str]:
    """Split oversized pieces, then merge tiny neighbours without exceeding the max."""
    sized = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) > MAX_CHUNK_CHARS:
            sized.extend(p.strip() for p in size_splitter.split_text(piece) if p.strip())
        else:
            sized.append(piece)

    merged = []
    for piece in sized:
        fits = bool(merged) and len(merged[-1]) + len(piece) + 2 <= MAX_CHUNK_CHARS
        if fits and (len(merged[-1]) < MIN_CHUNK_CHARS or len(piece) < MIN_CHUNK_CHARS):
            merged[-1] = merged[-1] + "\n\n" + piece
        else:
            merged.append(piece)
    return merged


def chunk_documents(docs:list[ParsedDocument])->list[dict]:
    """Split parsed documents into chunks"""

    chunks=[]
    for doc in docs:
        if not doc.text.strip():
            continue

        pieces=enforce_chunk_size(chunker.split_text(doc.text))

        for i,piece in enumerate(pieces):

            chunks.append({
                "source":doc.source,
                "source_type": doc.source_type,
                "chunk_id":i+1,
                "text":piece,
                "metadata": doc.metadata,
            })

    return chunks
