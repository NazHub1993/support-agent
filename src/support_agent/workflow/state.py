from typing import TypedDict

class AgentState(TypedDict):
    #Original user input
    question:str
    chat_list:str

    # intent classification
    intent:str

    # rewritten query
    rewritten_query : str
    retry_cnt : int

    # relevant or irrelevant
    relevant : bool

    # retrieved_chunks
    retrieved_chunks : list[dict]

    # after sentence-level-filtering of retrieved chunks
    refined_context_blocks: list[dict]

    # final response and its sources
    answer:str
    sources: list[str]
