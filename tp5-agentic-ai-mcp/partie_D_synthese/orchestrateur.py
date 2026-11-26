"""D - Orchestrateur LangGraph du SAV.

  START -> orchestrateur --(documentation)--> agent_documentaire --\
                |                                                  |--> orchestrateur --> END
                +-------(garantie)-----------> agent_garantie -----/

- L'orchestrateur classe la demande (UNE seule catégorie), délègue, puis reprend la main.
- Il termine dès que `reponse_finale` est disponible.
- agent_documentaire : outil DISTANT rag_multimodal (serveur MCP, client MCP).
- agent_garantie     : outil LOCAL consulter_garantie (registre en lecture seule).
"""
import os
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from common import get_llm, text_of
from partie_D_synthese.tools_garantie import consulter_garantie

MCP_RAG_URL = os.getenv("MCP_RAG_URL", "http://localhost:8001/mcp")
llm = get_llm()


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    image_ref: str | None
    categorie: Literal["documentation", "garantie"]
    agent: str
    reponse_finale: str


class Route(BaseModel):
    """Classement de la demande SAV."""

    categorie: Literal["documentation", "garantie"] = Field(
        description="'documentation' : dépannage / signification d'un voyant, pictogramme, procédure. "
        "'garantie' : vérification de garantie à partir d'un numéro de série."
    )


AGENT_BY_CATEGORY = {"documentation": "agent_documentaire", "garantie": "agent_garantie"}


# ------------------------------------------------------------------ orchestrateur
async def orchestrateur(
    state: State,
) -> Command[Literal["agent_documentaire", "agent_garantie", "__end__"]]:
    # Réponse finale disponible -> fin de l'exécution
    if state.get("reponse_finale"):
        return Command(goto=END)

    # Première passe : analyse de la demande et choix de l'agent spécialisé
    if not state.get("categorie"):
        question = text_of(state["messages"][-1])
        route = await llm.with_structured_output(Route).ainvoke(
            [
                SystemMessage("Tu es l'orchestrateur d'un SAV d'appareils électroniques. "
                              "Classe la demande dans exactement UNE catégorie."),
                HumanMessage(question + ("\n(Une photo est jointe.)" if state.get("image_ref") else "")),
            ]
        )
        agent = AGENT_BY_CATEGORY[route.categorie]
        return Command(update={"categorie": route.categorie, "agent": agent}, goto=agent)

    # Sécurité : un agent a rendu la main sans réponse
    return Command(update={"reponse_finale": "Je n'ai pas pu traiter votre demande."}, goto=END)


# ------------------------------------------------------------------ agents spécialisés
async def agent_documentaire(state: State) -> dict:
    client = MultiServerMCPClient({"rag": {"url": MCP_RAG_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()  # -> rag_multimodal (outil distant)
    agent = create_agent(
        llm,
        tools,
        system_prompt=(
            "Tu es l'agent documentaire du SAV. Pour toute question technique, appelle l'outil "
            "rag_multimodal en lui passant la question et, si fournie, la référence image "
            "(image_ref). Restitue sa réponse avec les sources."
        ),
    )
    content = text_of(state["messages"][-1])
    if state.get("image_ref"):
        content += f"\n\nRéférence de l'image jointe : {state['image_ref']}"
    result = await agent.ainvoke({"messages": [HumanMessage(content)]})
    answer = text_of(result["messages"][-1])
    return {"messages": [AIMessage(answer, name="agent_documentaire")], "reponse_finale": answer}


async def agent_garantie(state: State) -> dict:
    agent = create_agent(
        llm,
        [consulter_garantie],
        system_prompt=(
            "Tu es l'agent garantie du SAV. Extrais le numéro de série, appelle consulter_garantie "
            "et indique clairement : sous garantie ou non, date de fin, jours restants. "
            "Si le numéro est introuvable, dis-le."
        ),
    )
    result = await agent.ainvoke({"messages": [HumanMessage(text_of(state["messages"][-1]))]})
    answer = text_of(result["messages"][-1])
    return {"messages": [AIMessage(answer, name="agent_garantie")], "reponse_finale": answer}


# ------------------------------------------------------------------ graphe
def build_graph():
    g = StateGraph(State)
    g.add_node("orchestrateur", orchestrateur)
    g.add_node("agent_documentaire", agent_documentaire)
    g.add_node("agent_garantie", agent_garantie)
    g.add_edge(START, "orchestrateur")
    g.add_edge("agent_documentaire", "orchestrateur")  # rend la main à l'orchestrateur
    g.add_edge("agent_garantie", "orchestrateur")
    return g.compile()


graph = build_graph()
