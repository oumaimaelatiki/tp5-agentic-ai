"""Agent RAG multimodal (derrière l'outil MCP `rag_multimodal`).

L'agent dispose de 3 outils :
  - search_passages    : recherche dans le texte des manuels
  - search_figures     : recherche dans les légendes/descriptions des figures
  - describe_user_image: décrit la photo de l'utilisateur (modèle vision) ou, à défaut,
                         retrouve la figure associée à la référence d'image.
Il produit une réponse SOURCÉE (fichier + page / figure).
"""
import base64
import json
import os
from functools import lru_cache
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore

from common import get_embeddings, get_llm, text_of

DATA = Path(__file__).resolve().parent.parent / "data"


def _split_manual(path: Path) -> list[Document]:
    """Découpe un manuel Markdown par sections '## Titre (page N)'."""
    docs, title, buf = [], None, []

    def flush():
        if title and buf:
            page = title.rsplit("page", 1)[-1].strip(" )") if "page" in title else "?"
            docs.append(
                Document(
                    page_content=f"{title}\n" + "\n".join(buf).strip(),
                    metadata={"type": "passage", "source": path.name, "page": page},
                )
            )

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            flush()
            title, buf = line[3:].strip(), []
        elif title:
            buf.append(line)
    flush()
    return docs


@lru_cache(maxsize=1)
def _stores() -> tuple[InMemoryVectorStore, InMemoryVectorStore, list[dict]]:
    emb = get_embeddings()
    passages = [d for f in sorted((DATA / "manuels").glob("*.md")) for d in _split_manual(f)]
    figures = json.loads((DATA / "figures.json").read_text(encoding="utf-8"))
    fig_docs = [
        Document(
            page_content=f"{f['figure_id']} : {f['caption']}. {f['description']}",
            metadata={"type": "figure", **{k: f[k] for k in ("figure_id", "source", "page")}},
        )
        for f in figures
    ]
    p_store, f_store = InMemoryVectorStore(emb), InMemoryVectorStore(emb)
    p_store.add_documents(passages)
    f_store.add_documents(fig_docs)
    return p_store, f_store, figures


@tool
def search_passages(query: str) -> str:
    """Recherche des passages de texte dans les manuels."""
    docs = _stores()[0].similarity_search(query, k=3)
    return "\n\n".join(
        f"[Source: {d.metadata['source']}, p.{d.metadata['page']}]\n{d.page_content}" for d in docs
    )


@tool
def search_figures(query: str) -> str:
    """Recherche des figures/pictogrammes dans les manuels."""
    docs = _stores()[1].similarity_search(query, k=2)
    return "\n".join(
        f"[Source: {d.metadata['source']}, p.{d.metadata['page']}, {d.metadata['figure_id']}] {d.page_content}"
        for d in docs
    )


@tool
def describe_user_image(image_ref: str) -> str:
    """Décrit la photo fournie par l'utilisateur à partir de sa référence (ex: img_px200_01)."""
    for ext in ("png", "jpg", "jpeg"):
        path = DATA / "images" / f"{image_ref}.{ext}"
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode()
            vision = get_llm(os.getenv("VISION_MODEL"))
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": "Décris précisément cette photo d'écran/panneau d'appareil : "
                                             "couleur et état des voyants, pictogrammes, texte affiché."},
                    {"type": "image", "base64": b64, "mime_type": f"image/{'jpeg' if ext == 'jpg' else ext}"},
                ]
            )
            return text_of(vision.invoke([msg]))
    # Repli (jeu de données de démonstration sans fichier image)
    for fig in _stores()[2]:
        if image_ref in fig.get("photo_refs", []):
            return (f"(Photo non disponible en fichier ; association du registre) "
                    f"La photo {image_ref} correspond à : {fig['description']}")
    return f"Image '{image_ref}' introuvable."


SYSTEM_PROMPT = (
    "Tu es un agent RAG multimodal pour le SAV. Démarche : (1) si une référence d'image est "
    "fournie, appelle describe_user_image ; (2) appelle search_figures et search_passages ; "
    "(3) réponds en français UNIQUEMENT à partir des éléments trouvés, avec les étapes de "
    "résolution si disponibles. Termine par une section 'Sources' listant fichier, page et "
    "figure. Si rien de pertinent n'est trouvé, dis-le."
)


def answer_with_rag(question: str, image_ref: str | None = None) -> str:
    agent = create_agent(get_llm(), [search_passages, search_figures, describe_user_image], system_prompt=SYSTEM_PROMPT)
    content = question + (f"\n\nRéférence de l'image jointe : {image_ref}" if image_ref else "")
    result = agent.invoke({"messages": [{"role": "user", "content": content}]})
    return text_of(result["messages"][-1])
