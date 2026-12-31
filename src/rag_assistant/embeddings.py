"""Embedding backends: Ollama for local use, deterministic vectors for tests."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from rag_assistant.config import Settings
from rag_assistant.observability import start_span

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+", re.UNICODE)
_DEFAULT_DIM = 256
_STOP = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "are",
        "was",
        "les",
        "des",
        "une",
        "est",
        "dans",
        "pour",
        "pas",
        "plus",
        "par",
        "sur",
        "aux",
        "cet",
        "cette",
        "document",
        "fictif",
        "fictional",
        "fictive",
        "dummy",
    }
)


class DeterministicEmbeddings(Embeddings):
    """Hash-of-tokens vectors. Offline, no Ollama, stable across processes."""

    def __init__(self, dim: int = _DEFAULT_DIM) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _tokens(self, text: str) -> list[str]:
        raw = [t.lower() for t in _TOKEN_RE.findall(text)]
        tokens = [t for t in raw if len(t) >= 3 and t not in _STOP]
        grams = list(tokens)
        grams.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
        return grams

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._tokens(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            weight = 1.0 + min(len(token), 16) / 16.0
            for salt in range(4):
                digest = hashlib.sha256(f"{salt}:{token}".encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dim
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign * weight
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class TracedEmbeddings(Embeddings):
    """Wrap an embedder with spans. Never records input text."""

    def __init__(self, inner: Embeddings, model_name: str) -> None:
        self._inner = inner
        self.model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with start_span(
            "rag.embeddings",
            {
                "rag.operation": "embed_documents",
                "gen_ai.system": "ollama",
                "gen_ai.request.model": self.model_name,
                "rag.embedding_count": len(texts),
            },
        ):
            return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        with start_span(
            "rag.embeddings.query",
            {
                "rag.operation": "embed_query",
                "gen_ai.system": "ollama",
                "gen_ai.request.model": self.model_name,
            },
        ):
            return self._inner.embed_query(text)


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.use_fake_embeddings:
        return TracedEmbeddings(DeterministicEmbeddings(), "deterministic")
    from langchain_ollama import OllamaEmbeddings

    return TracedEmbeddings(
        OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        ),
        settings.ollama_embed_model,
    )


def embed_query(embeddings: Embeddings, text: str) -> Sequence[float]:
    return embeddings.embed_query(text)
