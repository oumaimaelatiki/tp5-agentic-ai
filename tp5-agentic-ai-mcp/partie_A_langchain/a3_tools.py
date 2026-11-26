"""A3 - Ajouter des tools (outils personnalisés) à l'agent."""
from datetime import datetime

from langchain.agents import create_agent
from langchain.tools import tool

from common import get_llm, text_of


@tool
def get_weather(city: str) -> str:
    """Retourne la météo (simulée) d'une ville."""
    data = {"casablanca": "27°C, ensoleillé", "paris": "12°C, nuageux", "rabat": "24°C, brise légère"}
    return data.get(city.lower(), f"Pas de données météo pour {city}.")


@tool
def calculate(expression: str) -> str:
    """Évalue une expression arithmétique simple (ex: '12 * (3 + 4)')."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Expression non autorisée."
    return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 (entrée filtrée)


@tool
def get_current_time() -> str:
    """Retourne la date et l'heure actuelles."""
    return datetime.now().strftime("%d/%m/%Y %H:%M:%S")


agent = create_agent(
    model=get_llm(),
    tools=[get_weather, calculate, get_current_time],
    system_prompt="Tu es un assistant. Utilise les outils quand c'est utile. Réponds en français.",
)

if __name__ == "__main__":
    q = "Quelle est la météo à Casablanca ? Et combien font 12 * (3 + 4) ?"
    result = agent.invoke({"messages": [{"role": "user", "content": q}]})
    for m in result["messages"]:
        m.pretty_print()
