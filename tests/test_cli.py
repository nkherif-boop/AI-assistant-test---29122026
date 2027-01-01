from __future__ import annotations

from rag_assistant.cli import build_parser
from rag_assistant.ingest import ingest
from rag_assistant.retrieve import retrieve


def test_parser_requires_command() -> None:
    parser = build_parser()
    args = parser.parse_args(["ask", "salaire net?"])
    assert args.command == "ask"
    assert args.question == "salaire net?"


def test_ingest_is_idempotent(settings) -> None:
    first = ingest(settings)
    second = ingest(settings)
    assert first == second
    chunks = retrieve("Alex Martin notice period", settings)
    assert any(c.source == "employment-contract-alex-martin.md" for c in chunks)
