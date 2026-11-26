"""A6 - Chatbot basé sur un RAG agentique (LangChain).

L'agent décide lui-même s'il doit interroger la base documentaire (tool
`retrieve_context`), peut relancer des recherches reformulées, et garde la
mémoire de la conversation.

Documents : déposer des .md / .txt / .pdf dans data/docs/
"""
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from common import get_llm, text_of
from rag_utils import build_vectorstore

vector_store = build_vectorstore()


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Recherche dans la base documentaire les passages utiles pour répondre à la question."""
    docs = vector_store.similarity_search(query, k=4)
    serialized = "\n\n".join(
        f"[Source: {d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )
    return serialized, docs


SYSTEM_PROMPT = (
    "Tu es un assistant RAG. Pour toute question factuelle sur les documents, appelle "
    "`retrieve_context` (reformule et relance la recherche si les résultats sont insuffisants). "
    "Réponds uniquement à partir des passages récupérés, cite les sources, et dis "
    "clairement si l'information est absente. Pour les salutations, réponds directement."
)

agent = create_agent(
    model=get_llm(),
    tools=[retrieve_context],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "rag-cli"}}
    print("Chatbot RAG agentique (tapez 'quit' pour sortir)")
    while (q := input("\nVous > ").strip()) and q.lower() not in {"quit", "exit"}:
        for step in agent.stream({"messages": [{"role": "user", "content": q}]}, config, stream_mode="values"):
            last = step["messages"][-1]
        print("Bot >", text_of(last))
