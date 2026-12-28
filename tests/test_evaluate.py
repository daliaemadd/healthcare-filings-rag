import json

import pytest

from filings_rag import config, evaluate, index, rag

LOOKUP = {
    "id": "a-01", "ticker": "AAA", "year": 2024, "type": "lookup", "question": "Revenue?",
    "answer": "$1,500 million", "expect": [["1,500", "1.5 billion"]], "min_match": 1,
    "source_text": ["Total revenue was $1,500 million."],
}
NO_ANSWER = {
    "id": "a-02", "ticker": "AAA", "year": 2024, "type": "unanswerable", "question": "2050?",
    "answer": None, "expect": [], "min_match": 0, "source_text": [],
}


@pytest.mark.parametrize(
    "text, expected, match",
    [
        ("There were 190 hospitals.", "190", True),
        ("It was 190.", "190", True),
        ("It was 1,190.", "190", False),
        ("It was 190.5.", "190", False),
        ("It was 190,000.", "190", False),
        ("It was $1.5 Billion", "1.5 billion", True),
        ("It was 21.5 billion", "1.5 billion", False),
    ],
)
def test_contains(text, expected, match):
    assert evaluate.contains(text, expected) is match


@pytest.mark.parametrize(
    "text, question, correct",
    [
        ("Revenue was $1,500 million [1].", LOOKUP, True),
        ("Revenue was $1.5 billion [1].", LOOKUP, True),
        ("Revenue was $1,400 million [1].", LOOKUP, False),
        (rag.REFUSAL, LOOKUP, False),
        (rag.REFUSAL, NO_ANSWER, True),
        ("It will be $9 billion [1].", NO_ANSWER, False),
    ],
)
def test_is_correct(text, question, correct):
    assert evaluate.is_correct(text, question) is correct


def test_citation_number_is_not_mistaken_for_a_figure():
    question = {**LOOKUP, "expect": [["5"]]}
    assert not evaluate.is_correct("There were six [5].", question)


def test_min_match_allows_partial_explanations():
    question = {**LOOKUP, "type": "explanation", "expect": [["a cat"], ["dog"], ["emu"]], "min_match": 2}
    assert evaluate.is_correct("A cat and a dog.", question)
    assert not evaluate.is_correct("A dog.", question)


@pytest.fixture
def project(monkeypatch, tmp_path):
    (tmp_path / "AAA_2024_10-K.html").write_text("<p>Total revenue was</p><p>$1,500 million.</p>")
    questions = tmp_path / "questions.jsonl"
    questions.write_text("\n".join(json.dumps(q) for q in (LOOKUP, NO_ANSWER)))
    monkeypatch.setattr(config, "FILINGS_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evaluate, "load_questions", lambda _, load=evaluate.load_questions: load(questions))
    passages = [
        {"chunk_id": "x#0", "text": "Unrelated."},
        {"chunk_id": "x#1", "text": "Total revenue was\n$1,500 million."},
    ]
    monkeypatch.setattr(index, "search", lambda *a, **kw: passages)

    def fake_ask(question, **kw):
        if question == "Revenue?":
            return rag.Answer("Revenue was $1,500 million [2].", passages, [2], [])
        return rag.Answer("It will be $9 [1].", passages, [1], ["bad figure"])

    monkeypatch.setattr(rag, "ask", fake_ask)
    return tmp_path


def test_run_scores_and_saves(project):
    summary = evaluate.run("baseline")["summary"]
    assert summary["recall_at_k"] == 1.0
    assert summary["mrr"] == 0.5
    assert summary["answer_accuracy"] == 1.0
    assert summary["citation_correct"] == 1.0
    assert summary["correct_refusals"] == 0.0
    assert json.loads((project / "results/baseline.json").read_text())["rows"]


def test_retrieval_only_skips_answers(project):
    report = evaluate.run("quick", retrieval_only=True)
    assert "answer_accuracy" not in report["summary"]


def test_quotes_must_exist_in_the_filing(project):
    bad = {**LOOKUP, "source_text": ["Total revenue was $9 million."]}
    assert evaluate.verify_sources([LOOKUP]) == []
    assert "quote not in filing" in evaluate.verify_sources([bad])[0]
