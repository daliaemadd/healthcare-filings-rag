"""Score the pipeline on eval/questions.jsonl.

Scoring is done in code, not by a model, so results are repeatable:
- retrieval: did a retrieved passage contain a known source quote?
- answer: does the answer contain the expected figures or key terms?
- citation: does a passage the answer cites contain a known source quote?
Key-term matching is approximate for "why" questions; read those by hand.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from . import config, index, rag
from .parse import html_to_lines

QUESTIONS = Path("eval/questions.jsonl")
RESULTS_DIR = Path("eval/results")
UNANSWERABLE = "unanswerable"


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Question ids must be unique")
    return rows


def verify_sources(questions: list[dict]) -> list[str]:
    """Return a message for every source quote not found in its filing."""
    problems, filings = [], {}
    for q in questions:
        key = f"{q['ticker']}_{q['year']}_10-K"
        if key not in filings:
            path = config.FILINGS_DIR / f"{key}.html"
            if not path.exists():
                raise SystemExit(
                    f"Missing filing. Run: filings download {q['ticker']} --year {q['year']}"
                )
            filings[key] = _flat(" ".join(html_to_lines(path.read_bytes())))
        if q["type"] != UNANSWERABLE and not q["source_text"]:
            problems.append(f"{q['id']}: no source quote")
        for quote in q["source_text"]:
            if _flat(quote) not in filings[key]:
                problems.append(f"{q['id']}: quote not in filing: {quote[:80]}")
    return problems


def contains(text: str, expected: str) -> bool:
    """Case-insensitive match that won't find 190 inside 1,190 or 190.5."""
    pattern = re.escape(expected.lower())
    if expected[0].isdigit():
        pattern = r"(?<!\d)(?<!\d[.,])" + pattern
    if expected[-1].isdigit():
        pattern += r"(?!\d|[.,]\d)"
    return re.search(pattern, _flat(text).lower()) is not None


def has_source(passage: dict, question: dict) -> bool:
    text = _flat(passage["text"])
    return any(_flat(quote) in text for quote in question["source_text"])


def source_rank(passages: list[dict], question: dict) -> int | None:
    for rank, passage in enumerate(passages, 1):
        if has_source(passage, question):
            return rank
    return None


def is_refusal(text: str) -> bool:
    return rag.REFUSAL.lower() in text.replace("\u2019", "'").lower()


def is_correct(text: str, question: dict) -> bool:
    if question["type"] == UNANSWERABLE:
        return is_refusal(text)
    if is_refusal(text):
        return False
    text = rag.CITATION.sub("", text)  # so "[5]" can't match a figure
    matched = sum(any(contains(text, e) for e in group) for group in question["expect"])
    return matched >= question["min_match"]


def score_question(question: dict, k: int, retrieval_only: bool) -> dict:
    row = {key: question[key] for key in ("id", "type", "question")}
    filters = {"k": k, "ticker": question["ticker"], "year": question["year"]}
    start = time.perf_counter()
    if retrieval_only:
        passages = index.search(question["question"], **filters)
    else:
        answer = rag.ask(question["question"], **filters)
    row["seconds"] = round(time.perf_counter() - start, 2)
    if not retrieval_only:
        # Exact figures skip search, but recall should still measure search.
        used_facts = answer.source == "facts"
        passages = (
            index.search(question["question"], **filters) if used_facts else answer.passages
        )
    row["source_rank"] = source_rank(passages, question)
    row["retrieved"] = [p["chunk_id"] for p in passages]
    if not retrieval_only:
        row.update(
            expected=question["answer"],
            answer=answer.text,
            correct=is_correct(answer.text, question),
            refused=is_refusal(answer.text),
            from_facts=used_facts,
            cited_source=None if used_facts else any(has_source(passages[n - 1], question) for n in answer.cited),
            warnings=answer.warnings,
        )
    return row


def _rate(rows: list[dict], test) -> float | None:
    return round(sum(bool(test(r)) for r in rows) / len(rows), 3) if rows else None


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != UNANSWERABLE]
    unanswerable = [r for r in rows if r["type"] == UNANSWERABLE]
    summary = {
        "questions": len(rows),
        "recall_at_k": _rate(answerable, lambda r: r["source_rank"]),
        "mrr": round(
            sum(1 / r["source_rank"] for r in answerable if r["source_rank"])
            / max(len(answerable), 1),
            3,
        ),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2),
    }
    if "correct" in rows[0]:
        answered = [r for r in answerable if not r["refused"]]
        wrong = [r for r in answered if not r["correct"]]
        summary.update(
            answer_accuracy=_rate(answerable, lambda r: r["correct"]),
            accuracy_by_type={
                kind: _rate([r for r in answerable if r["type"] == kind], lambda r: r["correct"])
                for kind in sorted({r["type"] for r in answerable})
            },
            accuracy_when_source_found=_rate(
                [r for r in answerable if r["source_rank"]], lambda r: r["correct"]
            ),
            correct_refusals=_rate(unanswerable, lambda r: r["correct"]),
            wrong_refusals=_rate(answerable, lambda r: r["refused"]),
            citation_correct=_rate(
                [r for r in answered if not r["from_facts"]], lambda r: r["cited_source"]
            ),
            answered_from_facts=sum(r["from_facts"] for r in rows),
            facts_accuracy=_rate([r for r in rows if r["from_facts"]], lambda r: r["correct"]),
            wrong_answers=len(wrong),
            wrong_answers_flagged=sum(bool(r["warnings"]) for r in wrong),
        )
    return summary


def run(
    label: str,
    k: int = config.TOP_K,
    retrieval_only: bool = False,
    limit: int | None = None,
    questions_path: Path = QUESTIONS,
) -> dict:
    if not re.fullmatch(r"[\w.-]+", label):
        raise SystemExit("Label may use only letters, numbers, '.', '_' and '-'")
    questions = load_questions(questions_path)
    if limit:
        # Spread a short run across companies and question types.
        questions = questions[:: max(1, len(questions) // limit)][:limit]
    if not questions:
        raise SystemExit("No questions to score")
    problems = verify_sources(questions)
    if problems:
        raise SystemExit("Fix these questions first:\n" + "\n".join(problems))
    rows = []
    for n, question in enumerate(questions, 1):
        row = score_question(question, k, retrieval_only)
        rows.append(row)
        found = f"source #{row['source_rank']}" if row["source_rank"] else "source not found"
        if question["type"] == UNANSWERABLE:
            found = "no source expected"
        outcome = "" if retrieval_only else ("  correct" if row["correct"] else "  WRONG")
        print(f"[{n}/{len(questions)}] {row['id']}  {found}{outcome}", flush=True)
    summary = summarize(rows)
    report = {
        "label": label,
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "questions": str(questions_path),
            "llm": None if retrieval_only else (
                config.ANTHROPIC_MODEL if config.LLM_PROVIDER == "anthropic" else config.LLM_MODEL
            ),
            "embeddings": f"{config.EMBED_MODEL} ({config.EMBED_PROVIDER})",
            "k": k,
            "chunking": config.CHUNKING,
            "search_mode": config.SEARCH_MODE,
            "rerank": config.RERANK,
            "use_facts": config.USE_FACTS,
        },
        "summary": summary,
        "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{label}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print()
    for name, value in summary.items():
        print(f"{name:28} {value}")
    print(f"\nSaved {path}")
    return report
