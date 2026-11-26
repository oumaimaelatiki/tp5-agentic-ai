# Partie C - MCP

```bash
# 1. Lancer le serveur MCP (streamable-http, port 8000)
python -m partie_C_mcp.server

# 2. Le tester avec MCP Inspector
npx @modelcontextprotocol/inspector
#    Transport : Streamable HTTP | URL : http://localhost:8000/mcp | Connect
#    Onglet Tools -> List Tools -> exécuter convert_currency / get_employee_info

# 3. Agent LangChain, puis agent LangGraph
python -m partie_C_mcp.client_agent_langchain
python -m partie_C_mcp.client_agent_langgraph

# 4. Agent n8n : voir n8n/README.md
```
