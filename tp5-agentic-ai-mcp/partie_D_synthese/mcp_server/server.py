"""Serveur MCP publiant l'outil distant `rag_multimodal` (streamable-http, port 8001).

Lancer :  python -m partie_D_synthese.mcp_server.server
Endpoint: http://localhost:8001/mcp
"""
from mcp.server.fastmcp import FastMCP

from partie_D_synthese.mcp_server.rag_agent import answer_with_rag

mcp = FastMCP("rag-multimodal-server", host="0.0.0.0", port=8001)


@mcp.tool()
def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Répond à une question de dépannage à partir des manuels (passages + figures).
    `image_ref` : référence optionnelle de la photo de l'utilisateur (ex: img_px200_01).
    Retourne une réponse sourcée."""
    return answer_with_rag(question, image_ref)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
