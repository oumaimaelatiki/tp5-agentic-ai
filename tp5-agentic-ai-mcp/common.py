"""Configuration partagée : LLM et embeddings pilotés par le fichier .env."""
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

load_dotenv()


def get_llm(model: str | None = None, **kwargs):
    """Retourne un chat model (ex: 'openai:gpt-4o-mini', 'ollama:llama3.1')."""
    name = model or os.getenv("LLM_MODEL", "openai:gpt-4o-mini")
    return init_chat_model(name, temperature=0, **kwargs)


def get_embeddings():
    return init_embeddings(os.getenv("EMBEDDINGS_MODEL", "openai:text-embedding-3-small"))


def text_of(message) -> str:
    """Extrait le texte d'un message (content str ou liste de blocs)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))
