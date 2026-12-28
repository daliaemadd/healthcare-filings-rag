import json

import pytest
from fastapi.testclient import TestClient

from filings_rag import config, facts, llm, rag, server

PASSAGE = {
    "text": "Costs rose because of well-known supply problems during the whole year.\nCosts | $1,234 | $999",
    "url": "https://www.sec.gov/a.htm", "company": "ABC", "year": 2024, "section": "Item 7",
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    (tmp_path / "ABC_2024_10-K.json").write_text(json.dumps(
        {"doc_id": "ABC_2024_10-K", "ticker": "ABC", "company": "ABC PHARMA INC", "year": 2024, "url": "u"}))
    (tmp_path / "ABC_2024_10-K.facts.json").write_text("{}")
    (tmp_path / "examples.json").write_text(json.dumps(
        [{"question": "Saved one?", "company": "ABC", "source": "search", "answer": "Yes [1]"}]))
    monkeypatch.setattr(config, "FILINGS_DIR", tmp_path)
    monkeypatch.setattr(config, "DEMO_DIR", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(server, "limits", server.Limits())
    monkeypatch.setattr(rag, "ask", lambda *a, **k: rag.Answer("Costs rose [1]", [PASSAGE], cited=[1]))
    return TestClient(server.app)


def ask(client, question="Why did costs rise at ABC?", **extra):
    return client.post("/api/ask", json={"question": question, **extra})


def test_answer_has_sources_and_page_loads(client):
    data = ask(client).json()
    assert data["company"] == "ABC" and data["passages"][0]["cited"]
    assert "#:~:text=Costs%20rose%20because%20of%20well%2Dknown" in data["passages"][0]["link"]
    page = client.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_info_lists_companies_with_revenue(client, tmp_path):
    assert client.get("/api/info").json()["companies"][0]["revenue"] is None
    (tmp_path / "ABC_2024_10-K.facts.json").write_text(json.dumps(
        {"Revenues": [{"start": "2024-01-01", "end": "2024-12-31", "value": 5_000_000_000}]}))
    assert client.get("/api/info").json()["companies"][0]["revenue"] == 5e9


def test_exact_figure_links_search_for_the_number():
    passage = {"text": "Long-term debt, excluding the current portion, 2024: $72,359 million", "section": "XBRL Debt", "url": "u"}
    assert server.passage_link(passage) == "u#:~:text=72%2C359"


def test_daily_cap_covers_everyone_but_not_examples(client, monkeypatch):
    monkeypatch.setattr(config, "MODEL_ANSWERS_PER_DAY", 1)
    assert ask(client).status_code == 200
    assert ask(client).status_code == 429
    assert ask(client, "Saved one?").json()["saved"]


def test_exact_figures_do_not_use_the_daily_cap(client, monkeypatch):
    monkeypatch.setattr(config, "MODEL_ANSWERS_PER_DAY", 0)
    monkeypatch.setattr(facts, "answer", lambda *a, **k: facts.FactAnswer("x", []))
    assert ask(client).status_code == 200


def test_hourly_limit_per_visitor(client, monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_HOUR", 1)
    monkeypatch.setattr(config, "TRUST_PROXY", True)
    send = lambda ip: client.post("/api/ask", json={"question": "Why, ABC?"}, headers={"x-forwarded-for": ip})
    assert [send("1.1.1.1").status_code, send("1.1.1.1").status_code, send("2.2.2.2").status_code] == [200, 429, 200]


def test_bad_requests(client):
    assert ask(client, "x" * 301).status_code == 422
    assert ask(client, "What was revenue?").status_code == 400
    assert ask(client, "What was revenue?", company="NOPE").status_code == 400


@pytest.mark.parametrize("error", [SystemExit("secret detail"), RuntimeError("secret detail")])
def test_errors_are_hidden_and_do_not_stop_the_server(client, monkeypatch, error):
    def fail(*a, **k):
        raise error

    monkeypatch.setattr(rag, "ask", fail)
    response = ask(client)
    assert response.status_code == 503 and "secret" not in response.text
    assert client.get("/health").status_code == 200


def test_claude_request(monkeypatch):
    sent = {}

    class Block:
        def __init__(self, type, text=""):
            self.type, self.text = type, text

    class Messages:
        def create(self, **kwargs):
            sent.update(kwargs)
            return type("R", (), {"content": [Block("thinking"), Block("text", " Hi [1] ")], "stop_reason": "end_turn"})

    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(llm, "_anthropic_client", lambda: type("C", (), {"messages": Messages()}))
    assert llm.generate("rules", "question") == "Hi [1]"
    assert sent["model"] == "claude-haiku-5-5" and "temperature" not in sent
