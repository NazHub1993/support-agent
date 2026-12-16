"""Pinecone vector store: indexing, deleting and counting chunks.

Layout on Pinecone (serverless):
    dense index  (settings.pinecone_dense_index)   OpenAI text-embedding-3-small, 1536 dims, cosine
    sparse index (settings.pinecone_sparse_index)  Pinecone's hosted pinecone-sparse-english-v0
                                                    (a learned keyword model, used instead of BM25)
Every chunk is written to both indexes under the same id and metadata. Each corpus lives in
its own namespace (settings.pinecone_namespace), so the Nova docs and the book eval never mix.
hybrid_search.py queries both indexes and fuses the two rankings with RRF.

Ids look like "<16 hex chars of sha256(source)>#<uuid5(source, text)>". They are deterministic,
so re-indexing the same chunk overwrites it, and the prefix lets us find every chunk of one
file with index.list(prefix=...), which is how a changed or deleted file is removed.
"""
import hashlib
import json
import uuid

from langchain_openai import OpenAIEmbeddings
from langsmith import traceable
from pinecone import NotFoundError, Pinecone, ServerlessSpec, SparseValues, Vector

from support_agent.config import get_settings
from support_agent.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

DENSE_DIM = 1536
SPARSE_MODEL = "pinecone-sparse-english-v0"
SPARSE_BATCH = 96          # most inputs the hosted sparse model accepts per request
ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "nova_retail")

pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
embedding_model = OpenAIEmbeddings(
    model=settings.embedding_model,
    api_key=settings.openai_api_key.get_secret_value(),
)

_indexes: dict[str, object] = {}


# ===================== Indexes ==================================================

def ensure_indexes() -> None:
    """Create the dense and sparse indexes if they do not exist yet (waits until ready)."""
    spec = ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region)
    if not pc.has_index(settings.pinecone_dense_index):
        pc.create_index(name=settings.pinecone_dense_index, spec=spec,
                        dimension=DENSE_DIM, metric="cosine", vector_type="dense")
        logger.info("index_created", index=settings.pinecone_dense_index)
    if not pc.has_index(settings.pinecone_sparse_index):
        pc.create_index(name=settings.pinecone_sparse_index, spec=spec,
                        metric="dotproduct", vector_type="sparse")   # sparse requires dotproduct
        logger.info("index_created", index=settings.pinecone_sparse_index)


def dense_index():
    return _index(settings.pinecone_dense_index)


def sparse_index():
    return _index(settings.pinecone_sparse_index)


def _index(name: str):
    if name not in _indexes:
        _indexes[name] = pc.Index(name=name)
    return _indexes[name]


# ===================== Embeddings ===============================================

def embed_sparse(texts: list[str], input_type: str) -> list[SparseValues]:
    """Sparse vectors from Pinecone's hosted model. input_type is "passage" or "query"."""
    vectors = []
    for start in range(0, len(texts), SPARSE_BATCH):
        result = pc.inference.embed(
            model=SPARSE_MODEL,
            inputs=texts[start:start + SPARSE_BATCH],
            parameters={"input_type": input_type, "truncate": "END"},
        )
        vectors += [SparseValues(indices=e.sparse_indices, values=e.sparse_values) for e in result]
    return vectors


# ===================== Ids ======================================================

def source_prefix(source: str) -> str:
    """Id prefix shared by every chunk of one source file."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16] + "#"


def chunk_point_id(source: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return source_prefix(source) + str(uuid.uuid5(ID_NAMESPACE, f"{source}:{digest}"))


# ===================== Writing ==================================================

def _metadata(chunk: dict) -> dict:
    # Pinecone metadata allows strings, numbers, booleans and lists of strings only,
    # so the parser's metadata dict is stored as a JSON string.
    return {
        "source": chunk["source"],
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "source_type": chunk.get("source_type") or "",
        "metadata_json": json.dumps(chunk.get("metadata") or {}, default=str),
    }


@traceable
def index_chunks(chunks, batch_size: int = 32, namespace: str | None = None) -> None:
    """Embed chunks (dense + sparse) and upsert them into both indexes."""
    namespace = namespace or settings.pinecone_namespace
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [chunk["text"] for chunk in batch]

        dense_vectors = embedding_model.embed_documents(texts)
        sparse_vectors = embed_sparse(texts, input_type="passage")

        dense, sparse = [], []
        for chunk, dense_values, sparse_values in zip(batch, dense_vectors, sparse_vectors):
            point_id = chunk_point_id(chunk["source"], chunk["text"])
            metadata = _metadata(chunk)
            dense.append(Vector(id=point_id, values=dense_values, metadata=metadata))
            if sparse_values.indices:      # a chunk with no keywords has nothing to store
                sparse.append(Vector(id=point_id, sparse_values=sparse_values, metadata=metadata))

        dense_index().upsert(vectors=dense, namespace=namespace, show_progress=False)
        if sparse:
            sparse_index().upsert(vectors=sparse, namespace=namespace, show_progress=False)
        print(f"Indexed {start + len(batch)} / {len(chunks)}")


# ===================== Deleting and counting ====================================

def delete_namespace(namespace: str | None = None) -> None:
    """Remove every vector of one corpus from both indexes."""
    namespace = namespace or settings.pinecone_namespace
    for index in (dense_index(), sparse_index()):
        try:
            index.delete(delete_all=True, namespace=namespace)
        except NotFoundError:
            pass                      # namespace does not exist yet: nothing to delete
    print(f"Cleared namespace: {namespace}")


def delete_source(source: str, namespace: str | None = None) -> int:
    """Remove every chunk that came from one source file. Returns how many ids were deleted."""
    namespace = namespace or settings.pinecone_namespace
    deleted = 0
    for index in (dense_index(), sparse_index()):
        ids = [vid for page in index.list(prefix=source_prefix(source), namespace=namespace)
               for vid in _ids(page)]
        for start in range(0, len(ids), 1000):           # delete accepts up to 1000 ids
            index.delete(ids=ids[start:start + 1000], namespace=namespace)
        deleted = max(deleted, len(ids))
    return deleted


def _ids(page) -> list[str]:
    # index.list yields pages; depending on the SDK version a page is a list of ids
    # or a response object with .vectors (each having .id).
    if isinstance(page, (list, tuple)):
        return [v if isinstance(v, str) else v.id for v in page]
    return [v.id for v in getattr(page, "vectors", [])]


def count(namespace: str | None = None) -> int:
    """Number of chunks stored for one corpus (dense index)."""
    namespace = namespace or settings.pinecone_namespace
    stats = dense_index().describe_index_stats()
    info = (stats.namespaces or {}).get(namespace)
    return info.vector_count if info else 0
