from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from support_agent.workflow.nodes import (
    chitchat_reply,
    classify_intent,
    escalate,
    generation_node,
    grader,
    
    retriever,
    rewrite_query,
    decline,

    collect_phone,
    clean_phone
)
from support_agent.workflow.routing import (
    route_after_classify,
    route_after_generate,
    route_after_grading,
)
from support_agent.workflow.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)

    # 1. Register the nodes (name -> function)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retriever", retriever)
    graph.add_node("grader", grader)
    
    graph.add_node("generate", generation_node)
    graph.add_node("chitchat_reply", chitchat_reply)
    graph.add_node("escalate", escalate)
    graph.add_node("decline", decline)

    graph.add_node("collect_phone",collect_phone)

    # 2. Entry point
    graph.add_edge(START, "classify_intent")

    # 3. Decision A: what kind of message is it?
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify
    )

    # 4. Straight part of the pipeline
    graph.add_edge("rewrite_query", "retriever")
    graph.add_edge("retriever", "grader")

    # 5. Decision B: did grading find relevant chunks?
    graph.add_conditional_edges(
        "grader",
        route_after_grading
        
    )

    

    # 6. Decision C: did the answer have enough coverage?
    graph.add_conditional_edges(
        "generate",
        route_after_generate,
        {
            "end": END,
            "rewrite_query": "rewrite_query",  # retry loop
            "collect_phone": "collect_phone",
        },
    )

    # 7. Terminal nodes
    graph.add_edge("chitchat_reply", END)
    graph.add_edge("collect_phone","escalate")
    graph.add_edge("escalate", END)
    graph.add_edge("decline", END)

    return graph.compile(checkpointer=MemorySaver())


app = build_graph()

