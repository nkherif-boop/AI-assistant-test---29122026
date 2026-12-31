"""Command-line entry: ingest, ask, ui."""

from __future__ import annotations

import argparse
import logging
import sys

from rag_assistant.config import get_settings
from rag_assistant.generate import answer
from rag_assistant.ingest import ingest
from rag_assistant.observability import configure, shutdown, start_span
from rag_assistant.query import QueryError


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _cmd_ingest(_args: argparse.Namespace) -> int:
    count = ingest()
    print(f"Ingested {count} chunks into the local Chroma store.")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    try:
        with start_span("rag.cli.ask", {"rag.operation": "cli_ask"}):
            result = answer(args.question)
    except QueryError as exc:
        print(f"Invalid query: {exc}", file=sys.stderr)
        return 2
    print(result.text)
    print()
    print("Sources:")
    if not result.sources:
        print("  (none)")
        return 0
    for chunk in result.sources:
        score = f" score={chunk.score:.3f}" if chunk.score is not None else ""
        print(f"  - {chunk.source} ({chunk.doc_type}){score}")
    return 0


def _cmd_ui(_args: argparse.Namespace) -> int:
    import os
    from pathlib import Path

    import streamlit.web.cli as stcli

    src_root = Path(__file__).resolve().parents[1]
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = str(src_root) + (os.pathsep + existing if existing else "")
    app = Path(__file__).with_name("ui.py")
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        "--server.address",
        "127.0.0.1",
        "--browser.gatherUsageStats",
        "false",
    ]
    stcli.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description="Local RAG over fictional contracts and payslips (Ollama + Chroma).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Embed seed documents into Chroma")
    ingest_p.set_defaults(func=_cmd_ingest)

    ask_p = sub.add_parser("ask", help="Ask a question with citations")
    ask_p.add_argument("question", help="Question in French or English")
    ask_p.set_defaults(func=_cmd_ask)

    ui_p = sub.add_parser("ui", help="Open the Streamlit UI on 127.0.0.1")
    ui_p.set_defaults(func=_cmd_ui)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    settings = get_settings()  # fail fast on bad env
    configure(settings)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    finally:
        shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
