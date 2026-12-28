import pytest

from filings_rag import config, index, rerank
from filings_rag.chunk import chunk_structured, make_chunks


def test_structured_chunks_record_headings_and_stop_at_items():
    lines = ["Item 7. MD&A", "Results of Operations", "Sales rose.", "Item 8. Notes", "Debt fell."]
    chunks = chunk_structured(lines)
    assert [c["section"] for c in chunks] == ["Item 7", "Item 8"]
    assert chunks[0]["context"] == "Item 7 > Results of Operations"
    assert "Sales rose." in chunks[0]["text"]


def test_split_table_repeats_column_headers():
    rows = [f"Row {i} | {i},000 | {i},500" for i in range(40)]
    chunks = chunk_structured(["In millions | 2024 | 2023", *rows], size=200)
    assert len(chunks) > 1
    assert all(c["text"].startswith("In millions | 2024 | 2023") for c in chunks)
    text = "\n".join(c["text"] for c in chunks)
    assert all(row in text for row in rows)


def test_item_heading_laid_out_as_a_table_row():
    chunks = chunk_structured(["ITEM 8. | FINANCIAL STATEMENTS", "Assets | $5"])
    assert chunks[-1]["section"] == "Item 8"


def test_long_paragraphs_split_without_losing_words():
    paragraph = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_structured([paragraph], size=300)
    assert " ".join(c["text"] for c in chunks) == paragraph
    assert max(len(c["text"]) for c in chunks) <= 300


def test_unknown_settings_are_clear_errors(monkeypatch):
    monkeypatch.setattr(config, "CHUNKING", "magic")
    with pytest.raises(SystemExit, match="CHUNKING"):
        make_chunks(["x"])
    monkeypatch.setattr(config, "SEARCH_MODE", "magic")
    with pytest.raises(SystemExit, match="SEARCH_MODE"):
        index.search("x")
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    monkeypatch.setattr(config, "RERANK", "1")
    with pytest.raises(SystemExit, match="RERANK"):
        index.search("x")


def test_fusion_rewards_agreement():
    a, b, c = ({"chunk_id": x} for x in "abc")
    fused = index.fuse([[a, b], [c, b]])
    assert fused[0] == b
    assert len(fused) == 3


def test_reranker_reorders(monkeypatch):
    class Model:
        def predict(self, pairs):
            return [float("revenue" in text) for _, text in pairs]

    monkeypatch.setattr(rerank, "_model", lambda: Model())
    passages = [{"search_text": "weather"}, {"search_text": "revenue"}]
    assert rerank.rerank("q", passages)[0]["search_text"] == "revenue"
    assert rerank.rerank("q", []) == []
