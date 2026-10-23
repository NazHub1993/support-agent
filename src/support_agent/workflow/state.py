from typing import Literal,TypedDict
from pydantic import BaseModel, Field


class Intent(BaseModel):
    intent: Literal["support_question", "chitchat", "human_request", "out_of_scope"] = Field(
        description=(
            "support_question: asks about the product, account, billing, orders or policies. "
            "chitchat: greeting, thanks or small talk. "
            "human_request: asks for a human agent or is clearly frustrated. "
            "out_of_scope: unrelated to our company, such as general knowledge, news, sports or coding help."
        )
    )


class ChunkGrade(BaseModel):
    """Result of grading one retrieved chunk."""

    relevant: bool = Field(
        description="True if the chunk contains information that helps answer the question."
    )


class Rewritten(BaseModel):
    rewritten:str=Field(description="Rewritten Query")


class Answer(BaseModel):
    """Result of the answer-generation step."""

    coverage: Literal["full", "partial", "none"] = Field(
        description=(
            "full: the context completely answers the question. "
            "partial: the context answers only part of it. "
            "none: the context does not answer it."
        )
    )
    answer: str = Field(
        description=(
            "A concise reply to the customer (up to 5 sentences), based only on the "
            "context, covering every key fact it gives for the question. "
            "Plain text, no markdown, no lists."
        )
    )
    


# ---------- Shared state that travels through the graph ----------

class AgentState(TypedDict):
    # Input
    question: str
    chat_history: list[dict]  # [{"role": "user", "content": "..."}, ...]

    # Intent classification
    intent: str

    # Query rewriting and retry loop
    rewritten_query: str
    retry_count: int

    # Retrieval and grading
    retrieved_chunks: list[dict]  # everything hybrid search returned
    relevant_chunks: list[dict]   # only the chunks that passed grading
    # optional, sentence-level filtering (build last)
    refined_context_blocks: list[dict]

    # Output
    coverage: str  # "full", "partial" or "none"
    answer: str
    sources: list[str]

    #the phone number for the ticket
    phone_number: str
