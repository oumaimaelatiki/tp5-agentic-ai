"""B1 - Concepts de base de LangGraph.

1. State + nodes + edges
2. Reducers (add_messages)
3. Arêtes conditionnelles (routage)
4. Agent ReAct à la main : LLM + ToolNode + tools_condition
5. Mémoire : checkpointer + thread_id
"""
from typing import Annotated, Literal, TypedDict

from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from common import get_llm, text_of


# ---------------------------------------------------------------- 1 & 3
class State(TypedDict):
    nombre: int
    parite: str


def analyser(state: State) -> dict:
    return {"parite": "pair" if state["nombre"] % 2 == 0 else "impair"}


def traiter_pair(state: State) -> dict:
    return {"nombre": state["nombre"] // 2}


def traiter_impair(state: State) -> dict:
    return {"nombre": state["nombre"] * 3 + 1}


def router(state: State) -> Literal["traiter_pair", "traiter_impair"]:
    return "traiter_pair" if state["parite"] == "pair" else "traiter_impair"


def demo_graphe_simple():
    g = StateGraph(State)
    g.add_node("analyser", analyser)
    g.add_node("traiter_pair", traiter_pair)
    g.add_node("traiter_impair", traiter_impair)
    g.add_edge(START, "analyser")
    g.add_conditional_edges("analyser", router)
    g.add_edge("traiter_pair", END)
    g.add_edge("traiter_impair", END)
    app = g.compile()
    print(app.invoke({"nombre": 7}))   # Collatz : 7 -> 22
    print(app.invoke({"nombre": 10}))  # 10 -> 5
    print(app.get_graph().draw_mermaid())


# ---------------------------------------------------------------- 2
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]  # reducer : on AJOUTE au lieu d'écraser


# ---------------------------------------------------------------- 4 & 5
@tool
def multiplier(a: int, b: int) -> int:
    """Multiplie deux entiers."""
    return a * b


def build_react_graph():
    tools = [multiplier]
    llm = get_llm().bind_tools(tools)

    def assistant(state: MessagesState):
        return {"messages": [llm.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("assistant", assistant)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", tools_condition)  # -> "tools" ou END
    g.add_edge("tools", "assistant")
    return g.compile(checkpointer=InMemorySaver())


def demo_react_avec_memoire():
    app = build_react_graph()
    cfg = {"configurable": {"thread_id": "demo"}}
    r = app.invoke({"messages": [HumanMessage("Combien font 12 fois 34 ? Je m'appelle Ali.")]}, cfg)
    print(text_of(r["messages"][-1]))
    r = app.invoke({"messages": [HumanMessage("Comment je m'appelle ?")]}, cfg)
    print(text_of(r["messages"][-1]))


if __name__ == "__main__":
    demo_graphe_simple()
    demo_react_avec_memoire()
