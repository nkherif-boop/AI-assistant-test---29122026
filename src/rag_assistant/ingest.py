"""Chunk seed documents and persist embeddings in Chroma."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_assistant.config import Settings, get_settings
from rag_assistant.documents import load_documents
from rag_assistant.embeddings import build_embeddings
from rag_assistant.observability import record_ingest, start_span
from rag_assistant.store import open_store, reset_collection

logger = logging.getLogger(__name__)


def chunk_documents(docs: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=min(settings.chunk_overlap, settings.chunk_size // 4),
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def ingest(
    settings: Settings | None = None,
    *,
    docs_dir: Path | None = None,
    persist_dir: Path | None = None,
) -> int:
    cfg = settings or get_settings()
    with start_span(
        "rag.ingest",
        {
            "rag.operation": "ingest",
            "gen_ai.request.model": cfg.ollama_embed_model,
            "rag.collection": cfg.collection_name,
        },
    ) as span:
        sources = load_documents(cfg, docs_dir=docs_dir)
        if not sources:
            raise ValueError("no documents to ingest")

        lc_docs = [
            Document(
                page_content=src.text,
                metadata={
                    "source": src.path.name,
                    "doc_type": src.doc_type,
                    "language": src.language,
                    "fictional": "true",
                },
            )
            for src in sources
        ]
        chunks = chunk_documents(lc_docs, cfg)
        embeddings = build_embeddings(cfg)
        reset_collection(cfg, persist_dir=persist_dir)
        store = open_store(cfg, embeddings, persist_dir=persist_dir)
        ids = [f"{chunk.metadata['source']}::{i}" for i, chunk in enumerate(chunks)]
        store.add_documents(chunks, ids=ids)
        source_files = sorted({src.path.name for src in sources})
        span.set_attribute("rag.source_count", len(sources))
        span.set_attribute("rag.chunk_count", len(chunks))
        span.set_attribute("rag.retrieved_sources", ",".join(source_files[:20]))
        record_ingest(len(chunks))
        logger.info("ingested %s chunks from %s files", len(chunks), len(sources))
        return len(chunks)
