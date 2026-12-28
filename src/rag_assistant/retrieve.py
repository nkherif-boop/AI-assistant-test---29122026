"""Retrieve cited chunks for a validated query."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

from langchain_core.documents import Document

from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import build_embeddings
from rag_assistant.query import normalize_query
from rag_assistant.store import open_store, similarity_search


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    content: str
    doc_type: str
    score: float | None


def _to_chunk(doc: Document, score: float | None) -> RetrievedChunk:
    meta = doc.metadata or {}
    source = str(meta.get("source") or "unknown")
    return RetrievedChunk(
        source=source,
        content=doc.page_content,
        doc_type=str(meta.get("doc_type") or "other"),
        score=score,
    )


def retrieve(
    query: str,
    settings: Settings | None = None,
    *,
    persist_dir: Path | None = None,
    k: int | None = None,
) -> list[RetrievedChunk]:
    cfg = settings or get_settings()
    cleaned = normalize_query(query, cfg)
    logger.info("retrieve k=%s query_chars=%s", k or cfg.retrieve_k, len(cleaned))
    embeddings = build_embeddings(cfg)
    store = open_store(cfg, embeddings, persist_dir=persist_dir)
    pairs = similarity_search(store, cleaned, k=k or cfg.retrieve_k)
    return [_to_chunk(doc, score) for doc, score in pairs]
