from support_agent.workflow.state import AgentState
from langgraph.graph import END
from typing import Literal
MAX_RETRIES=2


def route_after_classify(state: AgentState) -> Literal["rewrite_query", "chitchat_reply", "decline", "escalate", "collect_phone"]:
    if state["intent"] == "support_question":
        return "rewrite_query"
    if state["intent"] == "chitchat":
        return "chitchat_reply"
    if state["intent"] == "out_of_scope":
        return "decline"
    return "collect_phone"  # human_request


def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query", "escalate", "collect_phone"]:
    if len(state["relevant_chunks"]) > 0:
        return "generate"
    elif state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    return "collect_phone"


def route_after_generate(state: AgentState) -> Literal["end", "rewrite_query", "collect_phone"]:
    if state["coverage"] == "full":
        return "end"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    return "collect_phone"
    
