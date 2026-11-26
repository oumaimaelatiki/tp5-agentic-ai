# Activité Pratique N°5 — Agentic AI et MCP (LangChain & LangGraph)

Correction complète du TP : agents LangChain, RAG agentique avec LangGraph, serveur MCP
(streamable-http) et projet de synthèse « SAV » orchestré par LangGraph.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # puis renseigner les clés
```
Toutes les commandes se lancent **depuis la racine** du projet avec `python -m ...`.
Le modèle se change dans `.env` (`LLM_MODEL=openai:gpt-4o-mini`, `ollama:llama3.1`, etc.).

## Structure

```
common.py / rag_utils.py        LLM, embeddings, indexation RAG partagés
data/docs/                      documents indexés par le RAG (A6, B2)
partie_A_langchain/             a1 → a6
partie_B_langgraph/             b1, Agentic RAG, Streamlit
partie_C_mcp/                   serveur MCP, clients LangChain/LangGraph, n8n
partie_D_synthese/              orchestrateur SAV + serveur MCP rag_multimodal
langgraph.json                  configuration LangGraph Studio
```

## A — LangChain

| Travail demandé | Fichier | Commande |
|---|---|---|
| Agent simple | `a1_agent_simple.py` | `python -m partie_A_langchain.a1_agent_simple` |
| Mémoire | `a2_memoire.py` | `python -m partie_A_langchain.a2_memoire` |
| Tools personnalisés | `a3_tools.py` | `python -m partie_A_langchain.a3_tools` |
| DuckDuckGo, Tavily, PythonREPL | `a4_outils_predefinis.py` | `python -m partie_A_langchain.a4_outils_predefinis` |
| Middlewares (dynamic_model, dynamic_prompt, tool_error_handling, guardrails, HITL) | `a5_middlewares.py` | `python -m partie_A_langchain.a5_middlewares` |
| Chatbot RAG agentique | `a6_agentic_rag_chatbot.py` | `python -m partie_A_langchain.a6_agentic_rag_chatbot` |

## B — LangGraph

```bash
python -m partie_B_langgraph.b1_bases_langgraph          # concepts de base
python -m partie_B_langgraph.agentic_rag_graph           # test en console
streamlit run partie_B_langgraph/app_streamlit.py        # interface web
langgraph dev                                            # LangGraph Studio (graphe agentic_rag)
```
Pipeline Agentic RAG : `generate_query_or_respond → retrieve → grade_documents →
(generate_answer | rewrite_question → …)`, avec garde-fou à 2 reformulations.
Studio s'ouvre sur `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`
(clé `LANGSMITH_API_KEY` recommandée).

## C — MCP

Voir `partie_C_mcp/README.md` : serveur (2 tools : `convert_currency`, `get_employee_info`),
test avec `npx @modelcontextprotocol/inspector`, agents LangChain / LangGraph, agent n8n.

## D — Synthèse : SAV

```mermaid
flowchart LR
  S([START]) --> O{orchestrateur}
  O -- documentation --> D[agent_documentaire]
  O -- garantie --> G[agent_garantie]
  D -->|rend la main| O
  G -->|rend la main| O
  O -- reponse_finale --> E([END])
  D -. client MCP / streamable-http .-> M[(Serveur MCP :8001<br/>rag_multimodal)]
  M --> R[Agent RAG: passages + figures + vision]
  G --> T[[consulter_garantie<br/>registre CSV lecture seule]]
```

```bash
python -m partie_D_synthese.mcp_server.server     # terminal 1 (port 8001)
python -m partie_D_synthese.main                  # terminal 2 : exemples 1 et 2
pytest partie_D_synthese/tests                    # tests de la logique de garantie (sans LLM)
```
Points clés : une seule catégorie par demande (sortie structurée `Route`), retour systématique à
l'orchestrateur, fin dès que `reponse_finale` est renseignée, outil distant via client MCP,
outil local en lecture seule. La photo `img_px200_01` : déposer un fichier
`partie_D_synthese/data/images/img_px200_01.png` pour activer le modèle vision ; sinon l'outil
retombe sur l'association définie dans `data/figures.json`.

## Ressources
Vidéos du cours (Agentic AI LangChain, Agentic RAG, LangGraph, MCP, synthèse) et dépôt de référence
`mohamedYoussfi/agent-rag-as-tool-mcp-v2`.
