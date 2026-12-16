from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file=".env",env_file_encoding="utf-8",extra="ignore")

    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    #opeani
    openai_api_key:SecretStr
    llm_model: str ="gpt-4o-mini"
    judge_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Pinecone (serverless): one dense index + one sparse index, shared by every corpus.
    # Each corpus lives in its own namespace (the Nova docs, the book eval collections).
    pinecone_api_key: SecretStr
    pinecone_dense_index: str = "nova-dense"
    pinecone_sparse_index: str = "nova-sparse"
    pinecone_namespace: str = "nova_support_docs"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"        # the free Starter plan only offers aws us-east-1

    #Retrieval and CRAG
    reranker_model: str = "BAAI/bge-reranker-base" 
    crag_upper_threshold: float = Field(0.65, ge=0, le=1)
    crag_lower_threshold: float = Field(0.30, ge=0, le=1)

    # LangSmith Tracing
    langsmith_tracing : bool =False
    langsmith_api_key : SecretStr | None =None
    langsmith_project: str = "Customer-Support-Agent"

    database_url: SecretStr

    telegram_bot_token:str
    telegram_chat_id:str

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.judge_model == self.llm_model:
            raise ValueError("judge_model must differ from llm_model")
        if self.crag_lower_threshold >= self.crag_upper_threshold:
            raise ValueError(
                "crag_lower_threshold must be below crag_upper_threshold")
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError(
                "LANGSMITH_TRACING is on but LANGSMITH_API_KEY is missing")
        
        return self


_settings = None


def get_settings():
    # Build the settings only once, then reuse them.
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
