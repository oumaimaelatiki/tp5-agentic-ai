# Agent n8n utilisant le serveur MCP (streamable-http)

## 1. Démarrer n8n
```bash
docker run -it --rm -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```
Ouvrir http://localhost:5678 et créer un compte.

## 2. Construire le workflow
1. **Chat Trigger** : noeud *When chat message received*.
2. **AI Agent** : connecté au trigger.
   - *Chat Model* : OpenAI (ou Ollama / Groq) avec votre credential.
   - *Memory* : *Simple Memory* (mémoire de session).
   - *Tool* : noeud **MCP Client Tool** avec :
     - **Endpoint** : `http://host.docker.internal:8000/mcp`
       (si n8n tourne en Docker ; `http://localhost:8000/mcp` s'il tourne en local)
     - **Server Transport** : `HTTP Streamable`
     - **Authentication** : None
     - **Tools to Include** : All
3. *System message* de l'agent : « Tu es un assistant. Utilise les outils MCP pour convertir
   des devises et consulter les employés. »

## 3. Tester
Cliquer sur **Open chat** et poser :
- « Convertis 250 USD en MAD »
- « Quel est le poste de Sara ? »

Dans l'historique d'exécution, le noeud MCP Client Tool doit afficher les deux tools
`convert_currency` et `get_employee_info`.

> Ajoutez vos captures d'écran dans `partie_C_mcp/n8n/screenshots/` pour le rendu.
