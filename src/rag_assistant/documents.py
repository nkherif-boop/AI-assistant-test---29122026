"""Load seed documents from a confined directory (no path traversal)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.config import Settings

logger = logging.getLogger(__name__)

ALLOWED_SUFFIXES = frozenset({".md", ".txt"})
_CONTROL_CHARS = dict.fromkeys(range(32))
del _CONTROL_CHARS[ord("\n")]
del _CONTROL_CHARS[ord("\t")]
del _CONTROL_CHARS[ord("\r")]


@dataclass(frozen=True)
class SourceDocument:
    path: Path
    text: str
    doc_type: str
    language: str


def resolve_under(base: Path, candidate: Path) -> Path:
    """Resolve candidate and require it to stay inside base. Raises ValueError."""
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("path escapes the allowed documents directory") from exc
    return resolved


def infer_doc_type(path: Path) -> str:
    name = path.name.lower()
    if "paie" in name or "payslip" in name or "fiche" in name:
        return "payslip"
    if "contrat" in name or "contract" in name:
        return "contract"
    return "other"


def infer_language(text: str) -> str:
    lowered = text.lower()
    fr_hits = sum(token in lowered for token in ("salaire", "employeur", "congés", "fiche de paie"))
    en_hits = sum(token in lowered for token in ("salary", "employer", "payslip", "notice period"))
    if fr_hits > en_hits:
        return "fr"
    if en_hits > fr_hits:
        return "en"
    return "und"


def _sanitize_text(raw: str) -> str:
    return raw.translate(_CONTROL_CHARS).strip()


def iter_source_files(docs_dir: Path) -> list[Path]:
    if not docs_dir.exists():
        raise FileNotFoundError(f"documents directory not found: {docs_dir}")
    files: list[Path] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_symlink():
            logger.warning("skipping symlink")
            continue
        if not path.is_file():
            continue
        try:
            resolved = resolve_under(docs_dir, path)
        except ValueError:
            logger.warning("skipping file outside documents directory")
            continue
        if resolved.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        files.append(resolved)
    return files


def load_documents(settings: Settings, docs_dir: Path | None = None) -> list[SourceDocument]:
    root = (docs_dir or Path(settings.docs_path)).resolve()
    loaded: list[SourceDocument] = []
    for path in iter_source_files(root):
        size = path.stat().st_size
        if size > settings.max_doc_bytes:
            logger.warning("skipping oversized document (%s bytes)", size)
            continue
        text = _sanitize_text(path.read_text(encoding="utf-8"))
        if not text:
            continue
        loaded.append(
            SourceDocument(
                path=path,
                text=text,
                doc_type=infer_doc_type(path),
                language=infer_language(text),
            )
        )
    logger.info("loaded %s documents", len(loaded))
    return loaded
