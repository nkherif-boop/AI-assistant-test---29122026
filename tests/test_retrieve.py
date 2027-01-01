from __future__ import annotations

import pytest

from rag_assistant.config import Settings
from rag_assistant.embeddings import DeterministicEmbeddings
from rag_assistant.generate import RagAnswer, answer
from rag_assistant.query import QueryError, normalize_query
from rag_assistant.retrieve import retrieve


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class ScriptedLlm:
    def complete(self, prompt: str) -> str:
        assert "Camille" in prompt or "Alex" in prompt or "Context:" in prompt
        return "Réponse fictive basée uniquement sur le contexte fourni."


def test_deterministic_embeddings_rank_payslip() -> None:
    embedder = DeterministicEmbeddings()
    query = embedder.embed_query("salaire net Camille Dupont janvier 2026")
    payslip = embedder.embed_query(
        "Fiche de paie janvier 2026 Camille Dupont net à payer salaire net 2731"
    )
    contract_en = embedder.embed_query(
        "Indefinite employment contract Alex Martin notice period 30 days"
    )
    assert _dot(query, payslip) > _dot(query, contract_en)


def test_retrieve_payslip_for_net_salary(ingested: Settings) -> None:
    chunks = retrieve(
        "Quel est le salaire net de Camille Dupont en janvier 2026 ?",
        ingested,
    )
    sources = {chunk.source for chunk in chunks}
    assert "fiche-de-paie-2026-01-camille.md" in sources
    joined = " ".join(chunk.content for chunk in chunks)
    assert "2 731,45" in joined


def test_retrieve_contract_for_notice_period(ingested: Settings) -> None:
    chunks = retrieve("What is Alex Martin's notice period after probation?", ingested)
    sources = {chunk.source for chunk in chunks}
    assert "employment-contract-alex-martin.md" in sources
    joined = " ".join(chunk.content for chunk in chunks).lower()
    assert "30 days" in joined


def test_retrieve_trial_period_from_french_contract(ingested: Settings) -> None:
    chunks = retrieve("Quelle est la période d'essai de Camille Dupont ?", ingested)
    sources = {chunk.source for chunk in chunks}
    assert "contrat-cdi-camille-dupont.md" in sources


def test_answer_includes_retrieval_citations(ingested: Settings) -> None:
    result = answer(
        "Quel est le net à payer de Camille ?",
        ingested,
        llm=ScriptedLlm(),
    )
    assert isinstance(result, RagAnswer)
    assert "fictive" in result.text.lower() or "contexte" in result.text.lower()
    assert result.sources
    assert any(chunk.source.endswith(".md") for chunk in result.sources)


def test_empty_and_oversized_queries_rejected(settings: Settings) -> None:
    with pytest.raises(QueryError):
        normalize_query("   ", settings)
    with pytest.raises(QueryError):
        normalize_query("x" * (settings.max_query_chars + 1), settings)
    assert normalize_query("  salaire net  ", settings) == "salaire net"


def test_null_bytes_stripped_from_query(settings: Settings) -> None:
    assert normalize_query("salaire\x00 net", settings) == "salaire net"
