from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.config import Settings

REPO_DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        chroma_path=str(tmp_path / "chroma"),
        docs_path=str(REPO_DOCS),
        use_fake_embeddings=True,
        collection_name="test_docs",
        retrieve_k=4,
    )


@pytest.fixture
def ingested(settings: Settings) -> Settings:
    from rag_assistant.ingest import ingest

    ingest(settings)
    return settings
