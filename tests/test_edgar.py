import json

import pytest

from filings_rag import config, edgar


def columns(*rows):
    keys = ("form", "accessionNumber", "primaryDocument", "reportDate", "filingDate")
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


OLD = ("10-K", "0001-23-000001", "old.htm", "2022-12-31", "2023-02-20")
NEW = ("10-K", "0001-25-000009", "new.htm", "2024-12-31", "2025-02-20")
QUARTER = ("10-Q", "0001-25-000050", "q.htm", "2025-03-31", "2025-05-01")


class Response:
    def __init__(self, data):
        self.data, self.content = data, b"<p>filing</p>"

    def json(self):
        return self.data


@pytest.fixture
def sec(monkeypatch, tmp_path):
    urls = []

    def get(url):
        urls.append(url)
        if url == edgar.TICKERS_URL:
            return Response({"0": {"ticker": "ABC", "cik_str": 42, "title": "ABC Health"}})
        if url.endswith("CIK0000000042.json"):
            files = [{"name": "CIK0000000042-submissions-001.json"}]
            return Response({"filings": {"recent": columns(QUARTER, NEW), "files": files}})
        if url.endswith("submissions-001.json"):
            return Response(columns(OLD))
        return Response(None)

    monkeypatch.setattr(edgar, "_get", get)
    monkeypatch.setattr(config, "FILINGS_DIR", tmp_path)
    return urls


def test_downloads_latest_10k(sec):
    path = edgar.download_10k("abc")
    assert path.name == "ABC_2024_10-K.html"
    assert sec[-1].endswith("/data/42/000125000009/new.htm")
    assert json.loads(path.with_suffix(".json").read_text())["company"] == "ABC Health"


def test_searches_older_filing_lists(sec):
    assert edgar.download_10k("ABC", 2022).name == "ABC_2022_10-K.html"


def test_missing_year_is_a_clear_error(sec):
    with pytest.raises(SystemExit, match="No 10-K"):
        edgar.download_10k("ABC", 1999)


def test_requires_contact_email(monkeypatch):
    monkeypatch.setattr(config, "SEC_USER_AGENT", "")
    with pytest.raises(SystemExit, match="SEC_USER_AGENT"):
        edgar._get("https://www.sec.gov/")
