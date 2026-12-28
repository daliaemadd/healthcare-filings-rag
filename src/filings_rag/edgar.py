"""Find and download 10-K filings from SEC EDGAR."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from . import config

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


def _get(url: str) -> requests.Response:
    if "@" not in config.SEC_USER_AGENT:
        raise SystemExit(
            "Set SEC_USER_AGENT in .env to a name and contact email. "
            "The SEC asks for this and may block requests without it."
        )
    time.sleep(0.2)  # stay well under the SEC's request limit
    response = requests.get(
        url, headers={"User-Agent": config.SEC_USER_AGENT}, timeout=60
    )
    response.raise_for_status()
    return response


def lookup_cik(ticker: str) -> tuple[int, str]:
    for company in _get(TICKERS_URL).json().values():
        if company["ticker"].upper() == ticker.upper():
            return int(company["cik_str"]), company["title"]
    raise SystemExit(f"No SEC company found for ticker {ticker!r}")


def _rows(columns: dict) -> list[dict]:
    """EDGAR returns parallel lists; turn them into one dict per filing."""
    keys = ("form", "accessionNumber", "primaryDocument", "reportDate", "filingDate")
    return [dict(zip(keys, row)) for row in zip(*(columns[k] for k in keys))]


def pick_10k(rows: list[dict], year: int | None) -> dict | None:
    """Newest 10-K, or the one whose reporting period ended in `year`."""
    matches = [
        r
        for r in rows
        if r["form"] == "10-K" and (year is None or r["reportDate"][:4] == str(year))
    ]
    return max(matches, key=lambda r: r["filingDate"], default=None)


def find_10k(cik: int, year: int | None) -> dict:
    filings = _get(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json")).json()["filings"]
    found = pick_10k(_rows(filings["recent"]), year)
    # Companies that file often have their older filings in separate files.
    for older in filings.get("files", []):
        if found:
            break
        found = pick_10k(
            _rows(_get(SUBMISSIONS_URL.format(name=older["name"])).json()), year
        )
    if not found:
        raise SystemExit(f"No 10-K found for period ending in {year or 'any year'}")
    return found


def download_10k(ticker: str, year: int | None = None) -> Path:
    """Save the filing's HTML plus a small metadata file; return the HTML path."""
    ticker = ticker.upper()
    cik, company = lookup_cik(ticker)
    filing = find_10k(cik, year)
    url = ARCHIVE_URL.format(
        cik=cik,
        accession=filing["accessionNumber"].replace("-", ""),
        document=filing["primaryDocument"],
    )
    period_year = int(filing["reportDate"][:4])
    config.FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FILINGS_DIR / f"{ticker}_{period_year}_10-K.html"
    path.write_bytes(_get(url).content)
    meta = {
        "doc_id": path.stem,
        "ticker": ticker,
        "company": company,
        "year": period_year,
        "url": url,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def download_facts(html_path: Path) -> Path:
    """Save the company-wide XBRL figures reported in one downloaded filing."""
    meta = json.loads(html_path.with_suffix(".json").read_text())
    cik, accession = meta["url"].split("/")[-3:-1]
    concepts = _get(FACTS_URL.format(cik=int(cik))).json()["facts"].get("us-gaap", {})
    facts: dict[str, list[dict]] = {}
    for concept, data in concepts.items():
        for unit, entries in data["units"].items():
            for entry in entries:
                # Keep only what this filing itself reported.
                if entry["accn"].replace("-", "") == accession:
                    facts.setdefault(concept, []).append(
                        {
                            "start": entry.get("start"),
                            "end": entry["end"],
                            "value": entry["val"],
                            "unit": unit,
                        }
                    )
    if not facts:
        raise SystemExit(f"No XBRL figures found for {html_path.stem}")
    path = html_path.with_suffix(".facts.json")
    path.write_text(json.dumps(facts))
    return path
