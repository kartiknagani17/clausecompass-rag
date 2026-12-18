"""Chroma vector store and model factories."""
from __future__ import annotations

from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from .config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embeddings_provider == "fake":
        return DeterministicFakeEmbedding(size=256)
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=settings.embed_model)


def get_llm(settings: Settings, temperature: float = 0.0):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=settings.chat_model, temperature=temperature)


@lru_cache(maxsize=8)
def _client(persist_dir: str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=persist_dir)


def open_store(settings: Settings, collection: str | None = None) -> Chroma:
    settings.persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        client=_client(str(settings.persist_dir)),
        collection_name=collection or settings.collection,
        embedding_function=get_embeddings(settings),
        collection_metadata={"hnsw:space": "cosine"},
    )


def reset_collection(settings: Settings, collection: str) -> None:
    client = _client(str(settings.persist_dir))
    if collection in [c.name for c in client.list_collections()]:
        client.delete_collection(collection)


def collection_exists(settings: Settings, collection: str) -> bool:
    if not settings.persist_dir.exists():
        return False
    return collection in [c.name for c in _client(str(settings.persist_dir)).list_collections()]


def list_vendors(store: Chroma) -> list[str]:
    metas = store.get(include=["metadatas"])["metadatas"]
    return sorted({m["vendor"] for m in metas if m and "vendor" in m})
