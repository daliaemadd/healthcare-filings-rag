"""End-to-end tests with a real LanceDB and a stand-in for the model."""
import json
import re
import zlib

import pytest

from filings_rag import config, index, llm, rag


def fake_vector(text):
    vector = [0.01] * 256
    for word in re.findall(r"[a-z]+", text.lower()):
        vector[zlib.crc32(word.encode()) % 256] += 1.0
    return vector


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(config, "RERANK", "off")
    monkeypatch.setattr(llm, "embed_documents", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(llm, "embed_query", fake_vector)
    paths = []
    for ticker, revenue in (("AAA", "1,500"), ("BBB", "2,700")):
        path = tmp_path / f"{ticker}_2024_10-K.html"
        filler = "<p>" + "Clinics and hospitals operate nationwide. " * 60 + "</p>"
        path.write_text(f"{filler}<p>Total revenue was ${revenue} million.</p>{filler}")
        meta = {"doc_id": path.stem, "ticker": ticker, "company": ticker, "year": 2024, "url": "u"}
        path.with_suffix(".json").write_text(json.dumps(meta))
        paths.append(path)
    for path in paths:
        index.index_filing(path)
    return paths


def test_search_finds_passage_and_filters(corpus):
    hits = index.search("total revenue million", k=2, ticker="bbb", year=2024)
    assert "2,700" in hits[0]["text"]
    assert {h["ticker"] for h in hits} == {"BBB"}
    assert index.search("revenue", year=2001) == []


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_every_search_mode_finds_the_passage(corpus, monkeypatch, mode):
    monkeypatch.setattr(config, "SEARCH_MODE", mode)
    hits = index.search("What was total revenue (in millions)?", k=3, ticker="AAA")
    assert "1,500" in " ".join(h["text"] for h in hits)
    assert {h["ticker"] for h in hits} == {"AAA"}


def test_reindexing_does_not_duplicate(corpus):
    before = len(index.search("revenue", k=100))
    index.index_filing(corpus[0])
    assert len(index.search("revenue", k=100)) == before


def test_ask_returns_checked_answer(corpus, monkeypatch):
    prompts = []

    def fake_generate(system, prompt):
        prompts.append(prompt)
        return "Revenue was $1,500 million [1]."

    monkeypatch.setattr(llm, "generate", fake_generate)
    answer = rag.ask("total revenue million", ticker="AAA")
    assert "1,500" in prompts[0]
    assert answer.cited == [1]
    assert answer.warnings == []


PASSAGES = [{"text": "Revenue was $1,500 million.", "year": 2024}]


@pytest.mark.parametrize(
    "text, warning",
    [
        ("Revenue was $1,500 million in 2024 [1].", None),
        ("Revenue was $9,999 million [1].", "9999"),
        ("Revenue was $1,500 million [1][4].", "don't exist"),
        ("Revenue was $1,500 million.", "No valid citations"),
        (rag.REFUSAL, None),
    ],
)
def test_citation_checks(text, warning):
    _, warnings = rag.check_answer(text, PASSAGES)
    assert (warning in warnings[0]) if warning else warnings == []


def test_oversized_prompt_is_rejected():
    with pytest.raises(ValueError, match="NUM_CTX"):
        llm.generate("", "x" * 100_000)


def test_default_settings_fit_in_context():
    prompt = config.TOP_K * (max(config.CHUNK_CHARS, 2500) + 150) + len(rag.SYSTEM) + 500
    assert prompt / 2.5 < config.NUM_CTX - config.MAX_ANSWER_TOKENS
