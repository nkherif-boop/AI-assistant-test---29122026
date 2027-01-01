from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.config import Settings
from rag_assistant.documents import iter_source_files, load_documents, resolve_under
from rag_assistant.ingest import ingest


def test_load_seed_documents(settings: Settings) -> None:
    docs = load_documents(settings)
    names = {doc.path.name for doc in docs}
    assert "contrat-cdi-camille-dupont.md" in names
    assert "fiche-de-paie-2026-01-camille.md" in names
    assert "employment-contract-alex-martin.md" in names
    assert "payslip-2026-01-alex.md" in names
    assert all("FICTIF" in doc.text or "FICTIONAL" in doc.text for doc in docs)
    types = {doc.doc_type for doc in docs}
    assert "contract" in types
    assert "payslip" in types


def test_ingest_writes_chunks(settings: Settings) -> None:
    count = ingest(settings)
    assert count >= 4
    persist = Path(settings.chroma_path)
    assert persist.exists()
    assert any(persist.iterdir())


def test_skips_disallowed_extensions_and_symlinks(tmp_path: Path, settings: Settings) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "ok.md").write_text("# DOCUMENT FICTIF\nhello salaire net", encoding="utf-8")
    (docs / "payload.exe").write_bytes(b"MZ")
    target = tmp_path / "outside.md"
    target.write_text("secret", encoding="utf-8")
    link = docs / "escape.md"
    link.symlink_to(target)

    files = iter_source_files(docs)
    names = {path.name for path in files}
    assert names == {"ok.md"}


def test_resolve_under_blocks_traversal(tmp_path: Path) -> None:
    base = tmp_path / "docs"
    base.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        resolve_under(base, outside)
