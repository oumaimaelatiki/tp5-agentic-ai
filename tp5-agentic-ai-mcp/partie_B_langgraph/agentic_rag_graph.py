"""B2 - Agentic RAG avec LangGraph.

        START
          |
  generate_query_or_respond ---(pas d'appel d'outil)---> END
          |
       (tool call)
          v
       retrieve ----> grade_documents --pertinent--> generate_answer --> END
                           |
                       non pertinent
                           v
                    rewrite_question --> generate_query_or_respond

Le graphe `graph` est exposé pour LangGraph Studio (cf. langgraph.json).
"""
from typing import Literal

from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from common import get_llm
from rag_utils import build_vectorstore

MAX_REWRITES = 2

llm = get_llm()
vector_store = build_vectorstore()


@tool
def retrieve_documents(query: str) -> str:
    """Recherche dans la base documentaire (LangChain, LangGraph, MCP...)."""
    docs = vector_store.similarity_search(query, k=4)
    return "\n\n".join(f"[Source: {d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs)


tools = [retrieve_documents]


class RAGState(MessagesState):
    rewrites: int


def _last_question(state: RAGState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


# --------------------------------------------------------------------- noeuds
def generate_query_or_respond(state: RAGState):
    """Le LLM décide : répondre directement ou appeler l'outil de recherche."""
    system = SystemMessage(
        "Tu es un assistant. Pour toute question sur LangChain, LangGraph, MCP ou le RAG, "
        "utilise l'outil retrieve_documents. Pour les salutations ou le small talk, réponds directement."
    )
    response = llm.bind_tools(tools).invoke([system] + state["messages"])
    return {"messages": [response]}


class GradeDocuments(BaseModel):
    """Note de pertinence des documents récupérés."""

    binary_score: Literal["yes", "no"] = Field(description="'yes' si les documents sont pertinents pour la question")


def grade_documents(state: RAGState) -> Literal["generate_answer", "rewrite_question"]:
    """Arête conditionnelle : les documents sont-ils pertinents ?"""
    if state.get("rewrites", 0) >= MAX_REWRITES:
        return "generate_answer"  # garde-fou anti-boucle infinie
    context = state["messages"][-1].content
    grader = llm.with_structured_output(GradeDocuments)
    verdict = grader.invoke(
        f"Question : {_last_question(state)}\n\nDocuments :\n{context}\n\n"
        "Ces documents contiennent-ils des informations pertinentes pour répondre ?"
    )
    return "generate_answer" if verdict.binary_score == "yes" else "rewrite_question"


def rewrite_question(state: RAGState):
    """Reformule la question pour améliorer la recherche."""
    question = _last_question(state)
    response = llm.invoke(
        f"Reformule cette question pour mieux interroger une base documentaire. "
        f"Donne uniquement la question reformulée.\n\nQuestion : {question}"
    )
    return {"messages": [HumanMessage(response.content)], "rewrites": state.get("rewrites", 0) + 1}


def generate_answer(state: RAGState):
    """Génère la réponse finale à partir du contexte récupéré."""
    context = next(m.content for m in reversed(state["messages"]) if isinstance(m, ToolMessage))
    prompt = (
        "Réponds à la question uniquement avec le contexte ci-dessous, en français, "
        "en citant les sources. Si le contexte est insuffisant, dis-le.\n\n"
        f"Question : {_last_question(state)}\n\nContexte :\n{context}"
    )
    return {"messages": [llm.invoke(prompt)]}


# --------------------------------------------------------------------- graphe
def build_graph(checkpointer=None):
    g = StateGraph(RAGState)
    g.add_node("generate_query_or_respond", generate_query_or_respond)
    g.add_node("retrieve", ToolNode(tools))
    g.add_node("rewrite_question", rewrite_question)
    g.add_node("generate_answer", generate_answer)

    g.add_edge(START, "generate_query_or_respond")
    g.add_conditional_edges(
        "generate_query_or_respond", tools_condition, {"tools": "retrieve", END: END}
    )
    g.add_conditional_edges("retrieve", grade_documents)
    g.add_edge("generate_answer", END)
    g.add_edge("rewrite_question", "generate_query_or_respond")
    return g.compile(checkpointer=checkpointer)


# Exposé pour LangGraph Studio / `langgraph dev` (la persistance est gérée par la plateforme)
graph = build_graph()

if __name__ == "__main__":
    out = graph.invoke({"messages": [HumanMessage("À quoi servent les middlewares LangChain ?")], "rewrites": 0})
    out["messages"][-1].pretty_print()
