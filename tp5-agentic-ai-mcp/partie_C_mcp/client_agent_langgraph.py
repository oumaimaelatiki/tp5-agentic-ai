"""C - Même agent, mais construit explicitement avec LangGraph (StateGraph + ToolNode)."""
import asyncio
import os

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common import get_llm, text_of

MCP_URL = os.getenv("MCP_DEMO_URL", "http://localhost:8000/mcp")


async def build_graph():
    client = MultiServerMCPClient({"demo": {"url": MCP_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()
    llm = get_llm().bind_tools(tools)

    async def assistant(state: MessagesState):
        return {"messages": [await llm.ainvoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("assistant", assistant)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "assistant")
    g.add_conditional_edges("assistant", tools_condition)
    g.add_edge("tools", "assistant")
    return g.compile()


async def main():
    graph = await build_graph()
    out = await graph.ainvoke({"messages": [HumanMessage("Que gagne Karim en EUR ?")]})
    print(text_of(out["messages"][-1]))


if __name__ == "__main__":
    asyncio.run(main())
