"""Hybrid search on Pinecone: dense (semantic) + sparse (keyword) results fused with RRF."""
from langsmith import traceable

from support_agent.config import get_settings
from support_agent.logging import get_logger
from support_agent.pinecone_store import dense_index, embed_sparse, embedding_model, sparse_index

settings = get_settings()
logger = get_logger(__name__)

RRF_K = 60   # standard Reciprocal Rank Fusion constant: dampens the gap between top ranks


def rrf_fuse(rankings: list[list], top_k: int) -> list[tuple[str, float, dict]]:
    """Combine ranked match lists: each match scores sum(1 / (RRF_K + rank)) over the lists."""
    scores: dict[str, float] = {}
    metadata: dict[str, dict] = {}
    for ranking in rankings:
        for rank, match in enumerate(ranking, start=1):
            scores[match.id] = scores.get(match.id, 0.0) + 1.0 / (RRF_K + rank)
            metadata.setdefault(match.id, match.metadata or {})
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [(point_id, scores[point_id], metadata[point_id]) for point_id in best]


def _as_int(value):
    # Pinecone returns stored numbers as floats (3 -> 3.0); chunk ids are whole numbers.
    return int(value) if isinstance(value, float) and value.is_integer() else value


@traceable
def hybrid_search(query: str, top_k: int = 5, prefetch_k: int = 10):
    """Return the top_k chunks for the query as [{source, chunk_id, text, score}]."""
    namespace = settings.pinecone_namespace
    query_dense = embedding_model.embed_query(query)
    query_sparse = embed_sparse([query], input_type="query")[0]

    dense_hits = dense_index().query(
        vector=query_dense, top_k=prefetch_k, namespace=namespace, include_metadata=True,
    ).matches
    sparse_hits = []
    if query_sparse.indices:          # a query with no keywords (e.g. only stop words) skips this
        sparse_hits = sparse_index().query(
            sparse_vector=query_sparse, top_k=prefetch_k, namespace=namespace,
            include_metadata=True,
        ).matches

    hits = [
        {
            "source": meta["source"],
            "chunk_id": _as_int(meta["chunk_id"]),
            "text": meta["text"],
            "score": score,
        }
        for _, score, meta in rrf_fuse([dense_hits, sparse_hits], top_k)
    ]
    logger.info("hybrid_search_completed", query=query, results_count=len(hits),
                dense=len(dense_hits), sparse=len(sparse_hits))
    return hits
