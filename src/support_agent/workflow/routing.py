from support_agent.workflow.state import AgentState
from typing import Literal
MAX_RETRIES=2


def route_after_classify(state: AgentState) -> Literal["rewrite_query", "chitchat_reply", "decline", "escalate"]:
    if state["intent"] == "support_question":
        return "rewrite_query"
    if state["intent"] == "chitchat":
        return "chitchat_reply"
    if state["intent"] == "out_of_scope":
        return "decline"
    return "escalate"  # human_request


def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query", "escalate"]:
    if len(state["relevant_chunks"]) > 0:
        return "generate"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    return "escalate"

def route_after_generate(state: AgentState) -> Literal["end", "rewrite_query", "escalate"]:
    if state["coverage"] in ("full", "partial"):
        return "end"
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    return "escalate"
    
