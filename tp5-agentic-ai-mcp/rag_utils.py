"""Indexation de documents (partie A6 et B2) dans un vector store en mémoire."""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import get_embeddings

DOCS_DIR = Path(__file__).parent / "data" / "docs"


def load_documents(folder: Path = DOCS_DIR):
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs += TextLoader(str(path), encoding="utf-8").load()
        elif path.suffix.lower() == ".pdf":
            docs += PyPDFLoader(str(path)).load()
    return docs


def build_vectorstore(folder: Path = DOCS_DIR) -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(load_documents(folder))
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(chunks)
    return store
