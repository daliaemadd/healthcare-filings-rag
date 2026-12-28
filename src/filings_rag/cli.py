"""Command line: filings download | facts | index | search | ask | eval | serve"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config


def _add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("question")
    parser.add_argument("--ticker")
    parser.add_argument("--year", type=int)
    parser.add_argument("-k", type=int, default=config.TOP_K, help="passages to retrieve")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="filings")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download a 10-K")
    download.add_argument("ticker")
    download.add_argument("--year", type=int, help="year the reporting period ended")
    commands.add_parser("facts", help="get XBRL figures for every downloaded filing")
    commands.add_parser("export", help="write the bundle the hosted app ships with")
    commands.add_parser("import", help="load that bundle")
    serve = commands.add_parser("serve", help="run the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("index", help="index every downloaded filing")
    _add_filters(commands.add_parser("search", help="show retrieved passages only"))
    _add_filters(commands.add_parser("ask", help="answer a question with citations"))
    evaluate = commands.add_parser("eval", help="score the pipeline on eval/questions.jsonl")
    evaluate.add_argument("label", help="name for this run, such as baseline")
    evaluate.add_argument("-k", type=int, default=config.TOP_K, help="passages to retrieve")
    evaluate.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    evaluate.add_argument("--limit", type=int, help="score only this many questions")
    evaluate.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    args = parser.parse_args(argv)

    if args.command == "download":
        from .edgar import download_10k, download_facts

        path = download_10k(args.ticker, args.year)
        print(f"Saved {path}")
        print(f"Saved {download_facts(path)}")
    elif args.command == "facts":
        from .edgar import download_facts

        for path in sorted(config.FILINGS_DIR.glob("*.html")):
            print(f"Saved {download_facts(path)}")
    elif args.command == "export":
        from .index import export_demo

        print(f"Wrote {export_demo()}/")
    elif args.command == "import":
        from .index import import_demo

        print(f"Loaded {import_demo()} chunks")
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("filings_rag.server:app", host=args.host, port=args.port)
    elif args.command == "index":
        from .index import index_filing

        paths = sorted(config.FILINGS_DIR.glob("*.html"))
        if not paths:
            raise SystemExit("No filings yet. Run: filings download UNH")
        for path in paths:
            print(f"Indexing {path.name}")
            index_filing(path)
    elif args.command == "search":
        from .index import search

        for n, p in enumerate(search(args.question, args.k, args.ticker, args.year), 1):
            print(f"\n[{n}] {p['chunk_id']} {p['context'] or p['section']}")
            print(p["text"][:500])
    elif args.command == "eval":
        from .evaluate import run

        run(args.label, args.k, args.retrieval_only, args.limit, args.questions)
    else:
        from .rag import ask

        answer = ask(args.question, args.k, args.ticker, args.year)
        print(f"\n{answer.text}\n")
        for n in answer.cited:
            p = answer.passages[n - 1]
            print(f"[{n}] {p['company']}, 10-K {p['year']}, {p['section']}: {p['url']}")
        for warning in answer.warnings:
            print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
