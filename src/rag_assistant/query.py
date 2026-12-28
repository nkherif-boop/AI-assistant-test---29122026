"""Validate user questions before they reach the retriever or LLM."""

from __future__ import annotations

import re

from rag_assistant.config import Settings

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class QueryError(ValueError):
    """Raised when a user question is empty, too long, or malformed."""


def normalize_query(raw: str, settings: Settings) -> str:
    if raw is None:
        raise QueryError("query is required")
    text = _CONTROL.sub("", raw).strip()
    if not text:
        raise QueryError("query is empty")
    if len(text) > settings.max_query_chars:
        raise QueryError(f"query exceeds {settings.max_query_chars} characters")
    return text
