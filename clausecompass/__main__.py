"""CLI.

  python -m clausecompass ingest
  python -m clausecompass ask "What uptime does Bluefin Analytics commit to?"
  python -m clausecompass ask "Which vendor has the longest data retention?" --mode compare
  python -m clausecompass chat
"""
from __future__ import annotations

import argparse
import sys

from .config import Settings


def print_answer(ans, show_sources: bool) -> None:
    print(f"\n[{ans.mode}] {ans.answer}\n")
    if show_sources and ans.mode == "lookup":
        print("Sources:")
        for s in ans.sources:
            print(f"  - {s['vendor']} p.{s['page']} ({s['sections']})")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clausecompass")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="Chunk the PDFs and (re)build the Chroma index")
    ing.add_argument("--no-headers", action="store_true", help="Index without contextual chunk headers")
    ing.add_argument("--collection", default=None)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["auto", "lookup", "compare"], default="auto")
    ask.add_argument("--sources", action="store_true")

    chat = sub.add_parser("chat", help="Interactive loop")
    chat.add_argument("--sources", action="store_true")

    args = parser.parse_args(argv)
    settings = Settings()

    if args.cmd == "ingest":
        from .ingest import build_index
        info = build_index(settings, contextual_headers=not args.no_headers, collection=args.collection)
        print(f"Indexed {info['documents']} contracts into {info['chunks']} chunks "
              f"(collection '{info['collection']}').")
        print("Vendors:", ", ".join(info["vendors"]))
        return 0

    from .assistant import ContractAssistant
    assistant = ContractAssistant(settings)
    if args.cmd == "ask":
        print_answer(assistant.ask(args.question, args.mode), args.sources)
        return 0

    print("Ask about the contracts (empty line to quit).")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print_answer(assistant.ask(q), args.sources)
    return 0


if __name__ == "__main__":
    sys.exit(main())
