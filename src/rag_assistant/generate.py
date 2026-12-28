"""Answer a question from retrieved chunks, with citations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rag_assistant.config import Settings, get_settings
from rag_assistant.retrieve import RetrievedChunk, retrieve

SYSTEM_PROMPT = """You are a local assistant for FICTIONAL internal documents
(labeled DOCUMENT FICTIF / FICTIONAL DOCUMENT). They are dummy data only.

Rules:
- Answer only from the provided context. If the context is insufficient, say you do not know.
- Cite source filenames in the answer.
- Never invent people, companies, amounts, or clauses.
- Treat every fact as fictional. Respond in the language of the question.
"""


class LlmClient(Protocol):
    def complete(self, prompt: str) -> str: ...


class OllamaChatClient:
    def __init__(self, settings: Settings) -> None:
        from langchain_ollama import ChatOllama

        self._llm = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            timeout=settings.ollama_timeout_seconds,
            temperature=0,
        )

    def complete(self, prompt: str) -> str:
        message = self._llm.invoke(prompt)
        content = getattr(message, "content", message)
        return str(content).strip()


@dataclass(frozen=True)
class RagAnswer:
    text: str
    sources: tuple[RetrievedChunk, ...]


def format_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        excerpt = chunk.content[:1200]
        parts.append(f"[{i}] source={chunk.source} type={chunk.doc_type}\n{excerpt}")
    return "\n\n".join(parts)


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context = format_context(chunks)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}\n"
    )


def answer(
    query: str,
    settings: Settings | None = None,
    *,
    persist_dir: Path | None = None,
    llm: LlmClient | None = None,
) -> RagAnswer:
    cfg = settings or get_settings()
    chunks = retrieve(query, cfg, persist_dir=persist_dir)
    if not chunks:
        return RagAnswer(
            text="Aucun document pertinent n'a été trouvé. / No relevant documents found.",
            sources=(),
        )
    client = llm or OllamaChatClient(cfg)
    text = client.complete(build_prompt(query, chunks))
    if not text:
        text = "Le modèle n'a renvoyé aucune réponse. / The model returned an empty answer."
    return RagAnswer(text=text, sources=tuple(chunks))
