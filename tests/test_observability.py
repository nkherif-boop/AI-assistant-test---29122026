from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings, get_settings
from rag_assistant.generate import RagAnswer, answer
from rag_assistant.ingest import ingest
from rag_assistant.observability import (
    _secret_configured,
    configure,
    langchain_callbacks,
    redact_prompt_text,
    reset_for_tests,
    sanitize_question,
    shutdown,
    source_names,
    usage_attributes,
)
from rag_assistant.retrieve import retrieve


class ScriptedLlm:
    def complete(self, prompt: str) -> str:
        return "Réponse fictive basée uniquement sur le contexte fourni."


class _UsageMessage:
    usage_metadata = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    response_metadata = {"prompt_eval_count": 11, "eval_count": 7}


@pytest.fixture
def span_exporter():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    reset_for_tests()
    exporter = InMemorySpanExporter()
    yield exporter
    exporter.clear()
    reset_for_tests()


def _span_map(exporter) -> dict[str, Any]:
    return {span.name: span for span in exporter.get_finished_spans()}


def _all_attr_values(exporter) -> str:
    parts: list[str] = []
    for span in exporter.get_finished_spans():
        for value in span.attributes.values():
            parts.append(str(value))
    return " ".join(parts)


def test_ao_disabled_by_default(settings: Settings) -> None:
    reset_for_tests()
    assert settings.splunk_ao_enabled is False
    assert configure(settings) is False
    assert langchain_callbacks() == []
    count = ingest(settings)
    assert count >= 4
    shutdown(timeout_millis=100)


def test_ingest_and_ask_emit_expected_spans(settings: Settings, span_exporter) -> None:
    configure(settings, span_exporter=span_exporter, force=True)
    ingest(settings)
    names = {span.name for span in span_exporter.get_finished_spans()}
    assert "rag.ingest" in names
    assert "rag.embeddings" in names
    ingest_span = _span_map(span_exporter)["rag.ingest"]
    assert ingest_span.attributes["rag.chunk_count"] >= 4
    assert ingest_span.attributes["rag.source_count"] == 4
    assert "fiche-de-paie-2026-01-camille.md" in str(ingest_span.attributes["rag.retrieved_sources"])
    assert ingest_span.attributes["rag.latency_ms"] >= 0
    dumped = _all_attr_values(span_exporter)
    assert "2 731,45" not in dumped
    assert "2731" not in dumped
    assert "NIR" not in dumped

    span_exporter.clear()
    result = answer(
        "Quel est le salaire net de Camille Dupont en janvier 2026 ?",
        settings,
        llm=ScriptedLlm(),
    )
    assert isinstance(result, RagAnswer)
    names = {span.name for span in span_exporter.get_finished_spans()}
    assert "rag.ask" in names
    assert "rag.retrieve" in names
    assert "rag.chroma.search" in names
    assert "rag.embeddings.query" in names
    ask = _span_map(span_exporter)["rag.ask"]
    assert "salaire net" in ask.attributes["rag.question"]
    assert ask.attributes["gen_ai.request.model"] == settings.ollama_model
    assert "fiche-de-paie-2026-01-camille.md" in str(ask.attributes["rag.retrieved_sources"])
    assert ask.attributes["rag.retrieved_count"] >= 1
    assert ask.attributes["rag.latency_ms"] >= 0
    dumped = _all_attr_values(span_exporter)
    assert result.sources[0].content not in dumped
    assert "2 731,45" not in dumped
    assert "DOCUMENT FICTIF" not in dumped
    assert langchain_callbacks() == []


def test_retrieve_records_question_not_payload(ingested: Settings, span_exporter) -> None:
    configure(ingested, span_exporter=span_exporter, force=True)
    chunks = retrieve("What is Alex Martin's notice period after probation?", ingested)
    assert chunks
    retrieve_span = _span_map(span_exporter)["rag.retrieve"]
    assert "notice period" in retrieve_span.attributes["rag.question"]
    assert "employment-contract-alex-martin.md" in str(retrieve_span.attributes["rag.retrieved_sources"])
    dumped = _all_attr_values(span_exporter)
    assert chunks[0].content not in dumped


def test_rejects_credentials_in_console_url() -> None:
    with pytest.raises(ValidationError):
        Settings(splunk_ao_console_url="https://user:secret@console.example.internal")
    with pytest.raises(ValidationError):
        Settings(splunk_ao_console_url="file:///tmp/ao")


def test_rejects_credentials_in_otlp_endpoint() -> None:
    with pytest.raises(ValidationError):
        Settings(otel_exporter_otlp_endpoint="http://user:secret@127.0.0.1:4318")


def test_enabled_requires_ao_credentials(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPLUNK_AO_API_KEY", raising=False)
    monkeypatch.delenv("SPLUNK_AO_O11Y_TOKEN", raising=False)
    cfg = settings.model_copy(update={"splunk_ao_enabled": True, "splunk_ao_realm": "us0"})
    with pytest.raises(ValueError, match="SPLUNK_AO_O11Y_TOKEN"):
        configure(cfg, force=True)


def test_cwd_dotenv_token_seen_without_export(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPLUNK_AO_O11Y_TOKEN", raising=False)
    monkeypatch.delenv("SPLUNK_AO_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "SPLUNK_AO_O11Y_TOKEN=test-dotenv-o11y-token\n",
        encoding="utf-8",
    )
    get_settings.cache_clear()
    try:
        assert not _secret_configured("SPLUNK_AO_O11Y_TOKEN")
        get_settings()
        assert _secret_configured("SPLUNK_AO_O11Y_TOKEN")
    finally:
        get_settings.cache_clear()


def test_redact_prompt_drops_document_bodies() -> None:
    prompt = (
        "DOCUMENT FICTIF\nContext:\nsource=fiche-de-paie-2026-01-camille.md\n"
        "net à payer 2 731,45 EUR\nQuestion:\nQuel est le salaire net ?"
    )
    redacted = redact_prompt_text(prompt)
    assert "2 731,45" not in redacted
    assert "salaire net" in redacted
    assert "omitted" in redacted


def test_sanitize_question_strips_controls_and_truncates() -> None:
    dirty = "salaire\nnet\x00Camille"
    assert "\n" not in sanitize_question(dirty)
    assert "\x00" not in sanitize_question(dirty)
    long = "x" * 400
    cleaned = sanitize_question(long)
    assert len(cleaned) <= 257
    assert cleaned.endswith("…")


def test_source_names_are_filenames_only() -> None:
    class Chunk:
        source = "payslip-2026-01-alex.md"
        content = "secret-looking dummy IBAN"

    assert source_names([Chunk()]) == "payslip-2026-01-alex.md"
    assert "IBAN" not in source_names([Chunk()])


def test_usage_attributes_from_langchain_message() -> None:
    attrs = usage_attributes(_UsageMessage())
    assert attrs["gen_ai.usage.input_tokens"] == 11
    assert attrs["gen_ai.usage.output_tokens"] == 7
    assert attrs["gen_ai.usage.total_tokens"] == 18
