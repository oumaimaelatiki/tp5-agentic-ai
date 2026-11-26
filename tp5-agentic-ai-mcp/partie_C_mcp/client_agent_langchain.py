"""C - Agent LangChain utilisant le serveur MCP via streamable-http.

Prérequis : le serveur tourne (python -m partie_C_mcp.server)
Lancer :    python -m partie_C_mcp.client_agent_langchain
"""
import asyncio
import os

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from common import get_llm, text_of

MCP_URL = os.getenv("MCP_DEMO_URL", "http://localhost:8000/mcp")


async def main():
    client = MultiServerMCPClient({"demo": {"url": MCP_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()
    print("Tools MCP découverts :", [t.name for t in tools])

    agent = create_agent(get_llm(), tools, system_prompt="Tu es un assistant. Utilise les outils MCP. Réponds en français.")
    for q in [
        "Convertis 250 USD en MAD.",
        "Quel est le poste et le salaire de Sara ? Convertis son salaire en EUR.",
    ]:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": q}]})
        print(f"\n> {q}\n{text_of(result['messages'][-1])}")


if __name__ == "__main__":
    asyncio.run(main())
