import json

import pytest

from filings_rag import config, edgar, facts, index, llm, rag


def year(y, value):
    return {"start": f"{y}-01-01", "end": f"{y}-12-31", "value": value, "unit": "USD"}


FACTS = {
    "NetIncomeLoss": [year(2024, 200_000_000), year(2023, -50_000_000)],
    "Revenues": [
        year(2024, 1_500_000_000),
        year(2023, 1_200_000_000),
        {"start": "2024-10-01", "end": "2024-12-31", "value": 9, "unit": "USD"},
    ],
    "ResearchAndDevelopmentExpense": [year(2024, 150_500_000)],
    "EarningsPerShareDiluted": [year(2024, 2.5), year(2023, 2)],
    "EffectiveIncomeTaxRateContinuingOperations": [year(2024, 0.165), year(2023, 0.201)],
    "Goodwill": [year(2024, 1), year(2024, 2)],
    "Assets": [
        {"start": None, "end": "2024-12-31", "value": 5_000_000_000, "unit": "USD"},
        {"start": None, "end": "2024-06-30", "value": 7, "unit": "USD"},
    ],
}


@pytest.fixture(autouse=True)
def filings(monkeypatch, tmp_path):
    for ticker, company in (("ABC", "ABC PHARMA INC"), ("XYZ", "Xyzcare Health Corp")):
        stem = f"{ticker}_2024_10-K"
        meta = {"doc_id": stem, "ticker": ticker, "company": company, "year": 2024, "url": "u"}
        (tmp_path / f"{stem}.json").write_text(json.dumps(meta))
        (tmp_path / f"{stem}.facts.json").write_text(json.dumps(FACTS))
    monkeypatch.setattr(config, "FILINGS_DIR", tmp_path)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What was ABC's revenue in 2024?", "Revenue was $1,500 million in 2024. [1]"),
        ("ABC total assets 2024", "Total assets were $5,000 million in 2024. [1]"),
        ("How did ABC's revenue change in 2024?",
         "Revenue rose from $1,200 million in 2023 to $1,500 million in 2024, "
         "an increase of $300 million (25.0%). [1][2]"),
        ("What was ABC's effective tax rate in 2024 versus 2023?",
         "Effective income tax rate fell from 20.1% in 2023 to 16.5% in 2024, "
         "a decrease of 3.6 percentage points. [1][2]"),
        ("What was ABC's EPS?", "Diluted earnings per share was $2.50 in 2024. [1]"),
    ],
)
def test_exact_answers(question, expected):
    assert facts.answer(question).text == expected


@pytest.mark.parametrize(
    "question",
    ["What was ABC's R&D as a percentage of revenue in 2024?",
     "What percentage of ABC's revenue was R&D in 2024?"],
)
def test_ratio_divides_the_right_way_round(question):
    assert "10.0% in 2024 ($150.5 million of $1,500 million)" in facts.answer(question).text


def test_no_percentage_change_from_a_loss():
    text = facts.answer("How did ABC's net income change from 2023 to 2024?").text
    assert "from -$50 million in 2023 to $200 million in 2024" in text
    assert "%" not in text


@pytest.mark.parametrize(
    "question",
    [
        "What was ABC's Wonderdrug revenue in 2024?",
        "What was ABC's revenue in Texas in 2024?",
        "What was Moderna's revenue in 2024?",
        "Why did ABC's revenue increase in 2024?",
        "What drove ABC's revenue growth?",
        "What was ABC's fourth quarter revenue in 2024?",
        "What was ABC's basic earnings per share in 2024?",
        "How much income tax did ABC pay in 2024?",
        "What was ABC's revenue in 2025?",
        "What was ABC's goodwill in 2024?",  # conflicting values
        "What were ABC's revenue and net income in 2024?",
    ],
)
def test_anything_unclear_goes_to_search(question):
    assert facts.answer(question, ticker="ABC") is None


def test_unclear_company_goes_to_search():
    assert facts.answer("What was revenue in 2024?") is None
    assert facts.answer("Did ABC or Xyzcare have more revenue in 2024?") is None
    assert facts.answer("What was revenue in 2024?", ticker="ABC")


def test_ask_uses_facts_and_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(index, "search", lambda *a, **k: [])
    monkeypatch.setattr(llm, "generate", lambda *a: pytest.fail("LLM not needed"))
    question = "What was ABC's revenue in 2024?"
    answer = rag.ask(question)
    assert (answer.source, answer.cited) == ("facts", [1])
    monkeypatch.setattr(config, "USE_FACTS", False)
    assert rag.ask(question).source == "search"


def test_download_keeps_only_this_filings_figures(monkeypatch, tmp_path):
    html = tmp_path / "ABC_2024_10-K.html"
    url = "https://www.sec.gov/Archives/edgar/data/42/000125000009/new.htm"
    html.with_suffix(".json").write_text(json.dumps({"url": url}))
    entry = {"end": "2024-12-31", "val": 5}
    units = {"USD": [{**entry, "accn": "0001-25-000009"}, {**entry, "accn": "0001-26-000001"}]}

    class Response:
        def json(self):
            return {"facts": {"us-gaap": {"Assets": {"units": units}}}}

    monkeypatch.setattr(edgar, "_get", lambda url: Response())
    saved = json.loads(edgar.download_facts(html).read_text())
    assert len(saved["Assets"]) == 1
