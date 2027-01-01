from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings


def test_rejects_non_http_ollama_url() -> None:
    with pytest.raises(ValidationError):
        Settings(ollama_base_url="file:///etc/passwd")


def test_rejects_credentials_in_ollama_url() -> None:
    with pytest.raises(ValidationError):
        Settings(ollama_base_url="http://user:secret@127.0.0.1:11434")


def test_ao_defaults_off() -> None:
    cfg = Settings(use_fake_embeddings=True)
    assert cfg.splunk_ao_enabled is False
    assert cfg.otel_service_name == "rag-assistant"
    assert cfg.splunk_ao_project == "rag-assistant"
    assert cfg.splunk_ao_agent_stream == "rag-assistant-local"
    assert cfg.splunk_ao_realm is None
    assert cfg.splunk_ao_console_url is None
    assert cfg.otel_exporter_otlp_endpoint is None


def test_accepts_collection_path_alias(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLLECTION_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("RAG_USE_FAKE_EMBEDDINGS", "true")
    cfg = Settings()
    assert cfg.chroma_path.endswith("store")
    assert cfg.use_fake_embeddings is True
