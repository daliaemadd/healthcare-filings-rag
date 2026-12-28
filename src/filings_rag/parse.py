"""Turn a filing's HTML into clean lines of text."""
from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

BLOCK_TAGS = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]
HIDDEN = re.compile(r"display\s*:\s*none", re.I)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _table_to_text(table) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [_clean(td.get_text()) for td in tr.find_all(["td", "th"])]
        row = " | ".join(c for c in cells if c)
        # Filings put "$", ")" and "%" in their own cells; rejoin them.
        row = re.sub(r"([$(]) \| ", r"\1", row)
        row = re.sub(r" \| ([)%])", r"\1", row)
        if row:
            rows.append(row)
    return "\n".join(rows)


def html_to_lines(html: str | bytes) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=HIDDEN):
        if not tag.decomposed:
            tag.decompose()
    for table in soup.find_all("table"):
        # Nested tables are handled as part of their outer table.
        if table.find_parent("table") is None:
            table.replace_with("\n" + _table_to_text(table) + "\n")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    # No separator here: filings split single words across several <span>s.
    lines = (_clean(line) for line in soup.get_text().split("\n"))
    return [line for line in lines if line]
