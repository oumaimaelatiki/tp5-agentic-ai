# LangChain, LangGraph et MCP

## LangChain
LangChain est un framework pour construire des applications à base de LLM.
Depuis la version 1.0, la fonction `create_agent` crée un agent qui boucle entre
le modèle et des outils (tools) jusqu'à produire une réponse finale.

## Middlewares
Les middlewares LangChain permettent d'intercepter l'exécution de l'agent :
`@dynamic_prompt` change le prompt système, `@wrap_model_call` change le modèle
ou ses paramètres, `@wrap_tool_call` gère les erreurs d'outils, et
`HumanInTheLoopMiddleware` suspend l'exécution pour validation humaine.

## LangGraph
LangGraph modélise un agent comme un graphe d'états : des noeuds (fonctions),
des arêtes (transitions, éventuellement conditionnelles) et un état partagé.
Un checkpointer persiste l'état par thread_id, ce qui donne la mémoire.
LangGraph Studio permet de visualiser et déboguer le graphe.

## Agentic RAG
Dans un RAG agentique, le LLM décide s'il doit chercher dans la base, évalue la
pertinence des documents récupérés, puis reformule la question si nécessaire
avant de générer la réponse finale.

## MCP
Le Model Context Protocol (MCP) standardise l'exposition d'outils à des agents.
Un serveur MCP publie des tools ; un client MCP les découvre et les appelle.
Le transport streamable-http expose le serveur sur un endpoint HTTP, par
exemple http://localhost:8000/mcp.
