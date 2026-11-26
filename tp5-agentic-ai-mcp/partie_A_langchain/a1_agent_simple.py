"""A1 - Un agent simple avec LangChain (create_agent)."""
from langchain.agents import create_agent

from common import get_llm, text_of

agent = create_agent(
    model=get_llm(),
    system_prompt="Tu es un assistant pédagogique. Réponds en français, de façon concise.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Explique en deux phrases ce qu'est un agent IA."}]}
    )
    print(text_of(result["messages"][-1]))
