"""Store chunks in LanceDB and search them by meaning, keywords or both."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import lancedb
import pyarrow.parquet as parquet
from lancedb.index import FTS

from . import config, llm, rerank
from .chunk import make_chunks
from .parse import html_to_lines

BATCH = 32
RRF_K = 60  # standard constant for reciprocal rank fusion


def _table_name() -> str:
    return f"chunks_{config.CHUNKING}"  # one table per chunking version


def _open_table(db):
    try:
        return db.open_table(_table_name())
    except (FileNotFoundError, ValueError):
        return None


def index_filing(path: Path) -> int:
    """Parse, chunk, embed and store one filing. Safe to run again."""
    meta = json.loads(path.with_suffix(".json").read_text())
    chunks = make_chunks(html_to_lines(path.read_bytes()))
    if not chunks:
        raise SystemExit(f"No text found in {path}")
    for chunk in chunks:
        label = f"{meta['company']} 10-K {meta['year']} > {chunk['context']}\n"
        chunk["search_text"] = (label if chunk["context"] else "") + chunk["text"]
    rows = []
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        vectors = llm.embed_documents([c["search_text"] for c in batch])
        for offset, (chunk, vector) in enumerate(zip(batch, vectors)):
            number = start + offset
            rows.append(
                {**meta, **chunk, "chunk_id": f"{meta['doc_id']}#{number}", "vector": vector}
            )
        print(f"  embedded {len(rows)}/{len(chunks)} chunks", flush=True)

    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(config.DB_DIR))
    table = _open_table(db)
    if table is None:
        table = db.create_table(_table_name(), data=rows)
    else:
        table.delete(f"doc_id = '{meta['doc_id']}'")
        table.add(rows)
    _index_keywords(table)
    return len(rows)


def export_demo() -> Path:
    """Write the index and figures as a small bundle the hosted app can ship with."""
    table = _open_table(lancedb.connect(str(config.DB_DIR)))
    if table is None:
        raise SystemExit("Nothing to export. Run: filings index")
    target = config.DEMO_DIR / "filings"
    target.mkdir(parents=True, exist_ok=True)
    for path in config.FILINGS_DIR.glob("*.json"):
        shutil.copy(path, target / path.name)
    parquet.write_table(table.to_arrow(), config.DEMO_DIR / "chunks.parquet", compression="zstd")
    return config.DEMO_DIR


def import_demo() -> int:
    """Rebuild the search index from the bundle. No model or network needed."""
    rows = parquet.read_table(config.DEMO_DIR / "chunks.parquet")
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    config.FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    for path in (config.DEMO_DIR / "filings").glob("*.json"):
        shutil.copy(path, config.FILINGS_DIR / path.name)
    db = lancedb.connect(str(config.DB_DIR))
    _index_keywords(db.create_table(_table_name(), data=rows, mode="overwrite"))
    return rows.num_rows


def _index_keywords(table) -> None:
    table.create_index(
        "search_text", config=FTS(stem=True, remove_stop_words=True), replace=True
    )


def fuse(rankings: list[list[dict]]) -> list[dict]:
    """Reciprocal rank fusion: passages ranked well by several searches rise."""
    scores, passages = {}, {}
    for ranking in rankings:
        for rank, passage in enumerate(ranking, 1):
            key = passage["chunk_id"]
            passages.setdefault(key, passage)
            scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank)
    return [passages[key] for key in sorted(scores, key=lambda key: -scores[key])]


def search(
    query: str,
    k: int = config.TOP_K,
    ticker: str | None = None,
    year: int | None = None,
) -> list[dict]:
    if config.SEARCH_MODE not in ("vector", "keyword", "hybrid"):
        raise SystemExit(f"Unknown SEARCH_MODE: {config.SEARCH_MODE!r}")
    if config.RERANK not in ("off", "replace", "blend"):
        raise SystemExit(f"Unknown RERANK: {config.RERANK!r}")
    table = _open_table(lancedb.connect(str(config.DB_DIR)))
    if table is None:
        raise SystemExit(f"No {config.CHUNKING} index yet. Run: filings index")
    filters = []
    if ticker:
        if not ticker.replace("-", "").replace(".", "").isalnum():
            raise SystemExit(f"Not a valid ticker: {ticker!r}")
        filters.append(f"ticker = '{ticker.upper()}'")
    if year:
        filters.append(f"year = {int(year)}")

    fetch = k
    if config.RERANK != "off" or config.SEARCH_MODE == "hybrid":
        fetch = max(k, config.CANDIDATES)

    def run(request) -> list[dict]:
        if filters:
            request = request.where(" AND ".join(filters), prefilter=True)
        return request.limit(fetch).to_list()

    rankings = []
    if config.SEARCH_MODE != "keyword":
        rankings.append(run(table.search(llm.embed_query(query)).distance_type("cosine")))
    if config.SEARCH_MODE != "vector":
        words = re.sub(r"[^\w\s]", " ", query)
        rankings.append(run(table.search(words, query_type="fts")))
    passages = fuse(rankings)
    if config.RERANK != "off":
        reranked = rerank.rerank(query, passages[: config.CANDIDATES])
        # The reranker is good with sentences but weak on tables of figures, so
        # "blend" gives it one vote instead of letting it overrule the searches.
        passages = reranked if config.RERANK == "replace" else fuse([*rankings, reranked])
    return passages[:k]
