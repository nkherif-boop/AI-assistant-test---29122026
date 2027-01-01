"""Environment-backed settings. No secrets are required for local Ollama."""

from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_COLLECTION_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="llama3.2")
    ollama_embed_model: str = Field(default="nomic-embed-text")
    chroma_path: str = Field(
        default="./data/chroma",
        validation_alias=AliasChoices("CHROMA_PATH", "COLLECTION_PATH"),
    )
    docs_path: str = Field(default="./data/docs")
    collection_name: str = Field(default="internal_docs")
    max_query_chars: int = Field(default=2000, ge=1, le=20_000)
    retrieve_k: int = Field(default=4, ge=1, le=20)
    max_doc_bytes: int = Field(default=1_000_000, ge=1024)
    chunk_size: int = Field(default=1600, ge=128)
    chunk_overlap: int = Field(default=160, ge=0)
    ollama_timeout_seconds: float = Field(default=120.0, ge=1.0)
    use_fake_embeddings: bool = Field(
        default=False,
        validation_alias=AliasChoices("RAG_USE_FAKE_EMBEDDINGS", "USE_FAKE_EMBEDDINGS"),
    )
    splunk_ao_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "SPLUNK_AO_ENABLED",
            "OTEL_ENABLED",
            "splunk_ao_enabled",
            "otel_enabled",
        ),
    )
    otel_service_name: str = Field(
        default="rag-assistant",
        validation_alias=AliasChoices("OTEL_SERVICE_NAME", "otel_service_name"),
    )
    splunk_ao_project: str = Field(
        default="rag-assistant",
        validation_alias=AliasChoices("SPLUNK_AO_PROJECT", "splunk_ao_project"),
    )
    splunk_ao_agent_stream: str = Field(
        default="rag-assistant-local",
        validation_alias=AliasChoices("SPLUNK_AO_AGENT_STREAM", "splunk_ao_agent_stream"),
    )
    splunk_ao_console_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SPLUNK_AO_CONSOLE_URL", "splunk_ao_console_url"),
    )
    splunk_ao_realm: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SPLUNK_AO_REALM", "splunk_ao_realm"),
    )
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "otel_exporter_otlp_endpoint",
        ),
    )

    @field_validator("ollama_base_url")
    @classmethod
    def _http_url_only(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("OLLAMA_BASE_URL must be an http(s) URL with a host")
        if parsed.username or parsed.password:
            raise ValueError("OLLAMA_BASE_URL must not contain credentials")
        return value.strip().rstrip("/")

    @field_validator("collection_name")
    @classmethod
    def _safe_collection_name(cls, value: str) -> str:
        if not _COLLECTION_NAME_RE.fullmatch(value):
            raise ValueError("COLLECTION_NAME must be 1-63 letters, digits, _ or -")
        return value

    @field_validator("ollama_model", "ollama_embed_model")
    @classmethod
    def _safe_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[\w.\-:/]{1,128}", cleaned, flags=re.ASCII):
            raise ValueError("model name contains unsupported characters")
        return cleaned

    @field_validator("otel_service_name")
    @classmethod
    def _safe_service_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cleaned):
            raise ValueError("OTEL_SERVICE_NAME must be 1-64 letters, digits, '.', '_' or '-'")
        return cleaned

    @field_validator("otel_exporter_otlp_endpoint")
    @classmethod
    def _http_otlp_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("OTEL_EXPORTER_OTLP_ENDPOINT must be an http(s) URL with a host")
        if parsed.username or parsed.password:
            raise ValueError("OTEL_EXPORTER_OTLP_ENDPOINT must not contain credentials")
        return cleaned.rstrip("/")

    @field_validator("splunk_ao_project", "splunk_ao_agent_stream")
    @classmethod
    def _safe_ao_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cleaned):
            raise ValueError("SPLUNK_AO_PROJECT / SPLUNK_AO_AGENT_STREAM must be 1-64 letters, digits, '.', '_' or '-'")
        return cleaned

    @field_validator("splunk_ao_console_url")
    @classmethod
    def _http_console_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("SPLUNK_AO_CONSOLE_URL must be an http(s) URL with a host")
        if parsed.username or parsed.password:
            raise ValueError("SPLUNK_AO_CONSOLE_URL must not contain credentials")
        return cleaned.rstrip("/")

    @field_validator("splunk_ao_realm")
    @classmethod
    def _safe_realm(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not re.fullmatch(r"[A-Za-z0-9]{2,16}", cleaned):
            raise ValueError("SPLUNK_AO_REALM must be 2-16 alphanumeric characters (e.g. us0, eu0)")
        return cleaned.lower()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # pydantic-settings reads .env for declared fields only; secrets used via
    # os.environ (SPLUNK_AO_O11Y_TOKEN, SPLUNK_AO_API_KEY) need this inject.
    # Relative ".env" is cwd, matching Settings.env_file. Does not override.
    load_dotenv(".env")
    return Settings()
