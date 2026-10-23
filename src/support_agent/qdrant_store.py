import hashlib
import logging
import uuid

from qdrant_client import QdrantClient,models
from langchain_openai import OpenAIEmbeddings
from langsmith import traceable

from support_agent.logging import get_logger
logger=get_logger(__name__)

from support_agent.config import get_settings
settings=get_settings()

client=QdrantClient(url=settings.qdrant_url,api_key=settings.qdrant_api_key.get_secret_value())
embedding_model=OpenAIEmbeddings(model="text-embedding-3-small",api_key=settings.openai_api_key.get_secret_value())

ID_NAMESPACE=uuid.uuid5(
    uuid.NAMESPACE_DNS,
    "nova_retail"
)

#=====================================Create the collection==================================

def ensure_collection(name:str)->None:

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={
                "dense":models.VectorParams(size=1536,distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse":models.SparseVectorParams(modifier=models.Modifier.IDF)
            }
        )
        logger.info("collection_created",collection_name=name)
    else:
        logger.info("collection already exists",collection_name=name)

    client.create_payload_index(
        collection_name=name,
        field_name="source",
        field_schema=models.PayloadSchemaType.KEYWORD
    )



#=============================Generate unique chunk_id============================================
def chunk_point_id(source:str,text:str) -> str:

    digest=hashlib.sha256(text.encode("utf-8")).hexdigest()

    return str(
        uuid.uuid5(
            ID_NAMESPACE,
            f"{source}:{digest}"
        )
    )

#=============================Index the chunks=============================================
@traceable
def index_chunks(chunks,batch_size:int=5)->None:
    for start in range(0,len(chunks),batch_size):

        batch=chunks[start:start+batch_size]
        texts=[]

        for chunk in batch:
            texts.append(chunk["text"])
        
        dense_vectors=embedding_model.embed_documents(texts)

        points=[]

        for i,chunk in enumerate(batch):
            point=models.PointStruct(
                id=chunk_point_id(chunk["source"],chunk["text"]),
                vector={
                    "dense":dense_vectors[i],
                    "sparse":models.Document(
                        text=chunk["text"],
                        model="Qdrant/bm25"
                    )
                },
                payload={
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "source_type": chunk.get("source_type", ""),
                    "metadata": chunk.get("metadata", {}),
                }
            )
            points.append(point)
        
        client.upsert(collection_name=settings.qdrant_collection,points=points,wait=True)

        print(
            f"Indexed {start + len(batch)} / {len(chunks)}"
        )

