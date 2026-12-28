"""Environment-backed settings. No secrets are required for local Ollama."""

from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urlparse

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_COLLECTION_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
