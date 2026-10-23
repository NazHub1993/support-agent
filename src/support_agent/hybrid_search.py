from support_agent.qdrant_store import (embedding_model,client)
from qdrant_client import models
from langsmith import traceable

from support_agent.config import get_settings
settings=get_settings()

from support_agent.logging import get_logger
logger=get_logger(__name__)

COLLECTION=settings.qdrant_collection

@traceable
def hybrid_search(query:str,top_k:int=5,prefetch_k:int=10):

    query_dense=embedding_model.embed_documents([query])[0]

    result=client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(
                query=query_dense,
                using="dense",
                limit=prefetch_k
            ),
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25"),
                    using="sparse",
                    limit=prefetch_k
                
            )
        ],
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),
        limit=top_k,
        with_payload=True
    )
    hits=[]
    for point in result.points:
        hits.append({
            "source": point.payload["source"],
            "chunk_id": point.payload["chunk_id"],
            "text": point.payload["text"],
            "score": point.score,
        })

    logger.info(
        "hybrid_search_completed",
        query=query,
        results_count=len(hits),
    )
    return hits
