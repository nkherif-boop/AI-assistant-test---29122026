"""Chroma vector store helpers."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_assistant.config import Settings
from rag_assistant.observability import start_span


def persist_path(settings: Settings, persist_dir: Path | None = None) -> Path:
    path = (persist_dir or Path(settings.chroma_path)).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _chroma_client(settings: Settings, persist_dir: Path | None = None):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(
        path=str(persist_path(settings, persist_dir)),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _collection_names(listed: list[object]) -> set[str]:
    names: set[str] = set()
    for item in listed:
        if isinstance(item, str):
            names.add(item)
        else:
            names.add(str(getattr(item, "name", item)))
    return names


def reset_collection(settings: Settings, persist_dir: Path | None = None) -> None:
    client = _chroma_client(settings, persist_dir)
    if settings.collection_name in _collection_names(client.list_collections()):
        client.delete_collection(settings.collection_name)


def open_store(settings: Settings, embeddings: Embeddings, persist_dir: Path | None = None) -> Chroma:
    client = _chroma_client(settings, persist_dir)
    return Chroma(
        client=client,
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


def similarity_search(store: Chroma, query: str, k: int) -> list[tuple[Document, float]]:
    with start_span("rag.chroma.search", {"rag.k": k, "rag.operation": "chroma_search"}):
        return store.similarity_search_with_score(query, k=k)
