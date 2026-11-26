"""A4 - Outils prédéfinis : DuckDuckGo, Tavily, PythonREPLTool.

Prérequis : TAVILY_API_KEY dans .env (DuckDuckGo n'a pas besoin de clé).
Attention : PythonREPLTool exécute du code arbitraire -> à n'utiliser que dans un
environnement de confiance (idéalement sandboxé).
"""
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_experimental.tools import PythonREPLTool
from langchain_tavily import TavilySearch

from common import get_llm, text_of

duckduckgo = DuckDuckGoSearchRun()
tavily = TavilySearch(max_results=3)
python_repl = PythonREPLTool()

agent = create_agent(
    model=get_llm(),
    tools=[duckduckgo, tavily, python_repl],
    system_prompt=(
        "Tu es un assistant de recherche. Utilise DuckDuckGo ou Tavily pour le web, "
        "et Python pour les calculs. Pense à print() les résultats dans le REPL."
    ),
)

if __name__ == "__main__":
    questions = [
        "Cherche avec DuckDuckGo la dernière version stable de Python.",
        "Avec Tavily, trouve les nouveautés de LangChain 1.0.",
        "Calcule avec Python la somme des carrés des nombres de 1 à 100.",
    ]
    for q in questions:
        print("\n>>>", q)
        r = agent.invoke({"messages": [{"role": "user", "content": q}]})
        print(text_of(r["messages"][-1]))
