from langgraph.types import interrupt
from support_agent.notifications import send_telegram_message
from langchain_core.output_parsers import StrOutputParser
from support_agent.ticket import create_ticket
import logging
import re
from support_agent.workflow.state import AgentState, Answer, ChunkGrade, Intent,Rewritten
from support_agent.workflow.prompts import CLASSIFY_INTENT_PROMPT,REWRITE_QUERY_PROMPT,GRADE_CHUNK_PROMPT,GENERATE_ANSWER_PROMPT,CHITCHAT_PROMPT
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from support_agent.workflow import prompts

from support_agent.hybrid_search import hybrid_search


from support_agent.notifications import send_telegram_message

from pathlib import Path

from support_agent.workflow.llm import get_llm
llm=get_llm()


intent_llm=llm.with_structured_output(Intent)
generator_llm=llm.with_structured_output(Answer)
grader_llm=llm.with_structured_output(ChunkGrade)
rewriter_llm=llm.with_structured_output(Rewritten)

def format_chat_history(chat_history: list[dict]) -> str:
    """Turn the message list into plain text for a prompt."""
    lines = [f"{m['role']}: {m['content']}" for m in chat_history]
    return "\n".join(lines)


# I need to format the conetxt before passing it to the generate node
def format_context(chunks: list[dict]) -> str:
    """Turn chunks into one text block, tagging each with its source."""
    # ASSUMPTION: each chunk dict has the keys "text" and "source".
    parts = [f"[source: {c['source']}]\n{c['text']}" for c in chunks]
    return "\n\n".join(parts)

# ==============================Node1: Classify-Intent==================================


def classify_intent(state: AgentState):
    intent_chain = CLASSIFY_INTENT_PROMPT | intent_llm
    result = intent_chain.invoke({
        "question": state["question"],
        "chat_history": format_chat_history(state["chat_history"]),
    })
    return {"intent": result.intent}



#====================================Node2: Rewrite the query according to chat history
def rewrite_query(state:AgentState):
    question = state["question"]
    previous_question=state.get("rewritten_query","")
    chat_history=state["chat_history"]

    chat=format_chat_history(chat_history)

    rewrite_chain=REWRITE_QUERY_PROMPT | rewriter_llm

    result=rewrite_chain.invoke({
        "question":question,
        "previous_query":previous_question,
        "chat_history":chat
    })

    return {"rewritten_query":result.rewritten}

# ==================================Node3:Retriever==========================
def retriever(state:AgentState):
    question=state.get("rewritten_query","") or state["question"]

    chunks=hybrid_search(question)
    return {"retrieved_chunks":chunks}

#==================================Node4:Grader==============================
def grader(state:AgentState):
    question = state.get("rewritten_query", "") or state["question"]
    chunks=state["retrieved_chunks"]
    relevant_chunks=[]

    grader_chain=GRADE_CHUNK_PROMPT | grader_llm

    # grade all chunks in parallel; results come back in the same order
    results=grader_chain.batch(
        [{"question":question,"chunk":c["text"]} for c in chunks])
    for c,result in zip(chunks,results):
        if result.relevant == True:
            relevant_chunks.append(c)

    retry_count = state["retry_count"]
    if len(relevant_chunks) == 0:
        retry_count += 1

    return {"relevant_chunks": relevant_chunks, "retry_count": retry_count}


# ==============================Node5:Refiner(Sentence level Filter)=======
class sentence_filter(BaseModel):
    keep: bool = Field(
        description="According to whether the sentence is relevant against the query decide whether to keep it or not")

sentence_filtering_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a strict sentence evaluator against a given query."
         "If the sentence is relevant enough you return True"
         "If it is not , you return False"

         ),
        ("human", "query:{query}\n\n sentence:{sentence}")
    ]
)

sentence_filtering_chain = sentence_filtering_prompt | llm.with_structured_output(sentence_filter)

import re

logger = logging.getLogger(__name__)

# def refiner(state:AgentState):
#     question = state.get("rewritten_query", "") or state["question"]
#     relevant_chunks=state["relevant_chunks"]
#     blocks=[]

#     for i,doc in enumerate(relevant_chunks):
#         raw_context=""
#         sentences = re.split(r'(?<=[.!?])\s+',doc["text"])
#         for sentence in sentences:
#             result=sentence_filtering_chain.invoke({"query":question,"sentence":sentence})
#             if result.keep==True:
#                 raw_context=raw_context + "\n"+ sentence + "\n"
#         block={
#                 "text":raw_context,
#                 "source":doc["source"]
#             }
#         blocks.append(block)

        

#     return {"refined_context_blocks":blocks}


#==============================Node5:Generate=================================
generation_chain = GENERATE_ANSWER_PROMPT | generator_llm


def generation_node(state: AgentState):
    question = state.get("rewritten_query") or state["question"]
    relevant_chunks = state["relevant_chunks"]
    final_context = ""
    source_list = []

    for number, block in enumerate(relevant_chunks, start=1):
        final_context += f"[Excerpt {number}]\n{block['text']}\n\n"

        # "D:\...\return_policy.pdf" -> "return_policy.pdf"
        file_name = Path(block["source"]).name
        if file_name not in source_list:         # add each file only once
            source_list.append(file_name)

    result = generation_chain.invoke(
        {"question": question, "context": final_context})

    answer=result.answer

    if result.coverage == "partial":
        answer += prompts.PARTIAL_HANDOFF_NOTE

    # Anything short of full coverage sends the question back for another attempt,
    # so count it. Without this, "partial" answers looped with no retry limit.
    retry_count = state["retry_count"]
    if result.coverage != "full":
        retry_count += 1

    return {
        "coverage": result.coverage,
        "answer": answer,
        "sources": source_list,
        "retry_count": retry_count,
    }


# ---------- Node 6: chitchat_reply ----------
chitchat_chain = CHITCHAT_PROMPT | llm
def chitchat_reply(state: AgentState) -> dict:
  
    result = chitchat_chain.invoke({
        "question": state["question"],
        "chat_history": format_chat_history(state["chat_history"]),
    })
    return {"answer": result.content, "sources": []}


# ---------- Node 7: escalate ----------


def escalate(state: AgentState) -> dict:
    reason = "human_request" if state.get(
        "intent") == "human_request" else "no_answer"
    phone = state.get("phone_number", "")

    # 1. Save the ticket first. If this fails, don't claim a ticket exists.
    try:
        ticket_id = create_ticket(
            reason, state["question"], state["chat_history"], phone)
    except Exception:
        logger.exception("Could not save the support ticket, so no Telegram alert was sent")
        return {"answer": prompts.TICKET_FAILED_MESSAGE, "sources": []}

    # 2. Notify the team. A Telegram failure must not lose the ticket.
    recent = format_chat_history(state["chat_history"][-4:])
    sent = send_telegram_message(
        f"New support ticket #{ticket_id}\n"
        f"Reason: {reason}\n"
        f"Question: {state['question']}\n"
        f"Phone: {phone or 'not provided'}\n\n"
        f"Recent chat:\n{recent}"
    )
    if not sent:
        logger.warning("Ticket #%s was saved but the Telegram alert failed", ticket_id)

    # 3. Tell the customer.
    template = (
        prompts.HUMAN_REQUEST_MESSAGE if reason == "human_request"
        else prompts.ESCALATION_MESSAGE
    )
    return {"answer": template.format(ticket_id=ticket_id), "sources": []}

#=============Node 8: Out-Of-Scope Questions====================================
def decline(state: AgentState) -> dict:
    return {"answer": prompts.DECLINE_MESSAGE, "sources": []}




def clean_phone(raw: str) -> str:
    """Return the number without spaces/dashes/brackets, or "" if it looks invalid."""
    phone = re.sub(r"[ \-()]", "", raw.strip())
    if re.fullmatch(r"\+?\d{10,15}", phone):
        return phone
    return ""


def collect_phone(state: AgentState) -> dict:
    # Pauses the graph. The caller shows this text and sends the answer back.
    raw = interrupt(
        "The collected customer facing information is not enough to answer your question.So our team can reach you about this, please enter your phone number "
        "(or type 'skip'):"
    )
    return {"phone_number": clean_phone(raw)}
