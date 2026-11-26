"""A2 - Ajouter une mémoire (checkpointer) à l'agent.

La mémoire est liée à un `thread_id` : même thread = même conversation.
En production, remplacer InMemorySaver par SqliteSaver / PostgresSaver.
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from common import get_llm, text_of

agent = create_agent(
    model=get_llm(),
    system_prompt="Tu es un assistant. Réponds en français.",
    checkpointer=InMemorySaver(),
)


def ask(question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    return text_of(result["messages"][-1])


if __name__ == "__main__":
    print(ask("Bonjour, je m'appelle Salma.", "t1"))
    print(ask("Quel est mon prénom ?", "t1"))   # -> Salma (même thread)
    print(ask("Quel est mon prénom ?", "t2"))   # -> inconnu (autre thread)
