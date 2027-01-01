"""Retrieve cited chunks for a validated query."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

from langchain_core.documents import Document

from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import build_embeddings
from rag_assistant.observability import record_query, sanitize_question, source_names, start_span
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
    top_k = k or cfg.retrieve_k
    logger.info("retrieve k=%s query_chars=%s", top_k, len(cleaned))
    with start_span(
        "rag.retrieve",
        {
            "rag.operation": "retrieve",
            "rag.question": sanitize_question(cleaned),
            "rag.k": top_k,
            "gen_ai.request.model": cfg.ollama_embed_model,
            "rag.collection": cfg.collection_name,
        },
    ) as span:
        embeddings = build_embeddings(cfg)
        store = open_store(cfg, embeddings, persist_dir=persist_dir)
        pairs = similarity_search(store, cleaned, k=top_k)
        chunks = [_to_chunk(doc, score) for doc, score in pairs]
        span.set_attribute("rag.retrieved_count", len(chunks))
        span.set_attribute("rag.retrieved_sources", source_names(chunks))
        record_query("retrieve")
        return chunks
