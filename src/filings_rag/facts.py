"""Answer questions about standard company-wide figures without the LLM.

Figures come from the XBRL data each company files with its 10-K, and all math
is done here. A question is only answered this way if every word in it is
understood. Anything else, such as a product, a segment or "why", returns None
and goes to search.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Metric:
    label: str
    pattern: str  # how questions refer to it
    concepts: tuple[str, ...]  # XBRL names, best first
    kind: str = "money"  # money | per_share | percent
    verb: str = "was"


# Longer, more specific phrases must come before shorter ones they contain.
METRICS = [
    Metric("Cost of goods sold", r"costs? of (sales|goods sold|products sold|revenues?)",
           ("CostOfGoodsAndServicesSold", "CostOfRevenue")),
    Metric("Diluted earnings per share",
           r"(diluted )?(earnings per (common )?share|eps)( diluted)?|diluted (earnings|net income) per share",
           ("EarningsPerShareDiluted",), "per_share"),
    Metric("Net cash provided by operating activities",
           r"(net )?(operating cash flows?|cash flows? from operat(ions|ing activities)"
           r"|cash (flows? )?(provided|generated) by operat(ions|ing activities))",
           ("NetCashProvidedByUsedInOperatingActivities",)),
    Metric("Cash and cash equivalents", r"cash and (cash )?equivalents",
           ("CashAndCashEquivalentsAtCarryingValue",), verb="were"),
    Metric("Cash dividends paid", r"(cash )?dividends?( payments?)?",
           ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"), verb="were"),
    Metric("Capital expenditures", r"capital (expenditures?|spending)|capex",
           ("PaymentsToAcquirePropertyPlantAndEquipment",), verb="were"),
    Metric("Research and development expenses",
           r"(research (and|&) development|r&d)( (expenses?|costs?|spending))?",
           ("ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"), verb="were"),
    Metric("Selling, general and administrative expenses",
           r"(selling, general,? (and|&) administrative|marketing, selling,? (and|&) administrative"
           r"|selling, informational,? (and|&) administrative|sg&a)( (expenses?|costs?|spending))?",
           ("SellingGeneralAndAdministrativeExpense",), verb="were"),
    Metric("Interest expense", r"interest expenses?",
           ("InterestExpense", "InterestExpenseNonoperating")),
    Metric("Effective income tax rate", r"(effective )?(income )?tax rate",
           ("EffectiveIncomeTaxRateContinuingOperations",), "percent"),
    Metric("Income tax expense", r"income tax (expenses?|provision)|provision for income taxes",
           ("IncomeTaxExpenseBenefit",)),
    Metric("Operating income",
           r"operating (income|profits?|earnings)|(income|earnings|profits?) from operations",
           ("OperatingIncomeLoss",)),
    Metric("Net income attributable to the company's shareholders",
           r"net (income|earnings|profits?)|bottom line|profits?", ("NetIncomeLoss",)),
    Metric("Long-term debt, excluding the current portion", r"long[- ]term debt",
           ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations")),
    Metric("Total assets", r"total assets", ("Assets",), verb="were"),
    Metric("Total liabilities", r"total liabilities", ("Liabilities",), verb="were"),
    Metric("Shareholders' equity", r"(share|stock)holders'? equity", ("StockholdersEquity",)),
    Metric("Goodwill", r"goodwill", ("Goodwill",)),
    Metric("Inventories", r"inventor(y|ies)", ("InventoryNet",), verb="were"),
    Metric("Revenue", r"(total )?(revenues?|sales)", ("Revenues",)),
]

# Words that don't change which figure is being asked for.
FILLER = set(
    """a about according an and annual annually as at attributable balance balances be been between
    billion by came change changed common company company's compare compared consolidated decline
    declined decrease decreased did difference do does dollars down drop dropped during earn earned
    end ended ending expense fall fell figure fiscal for from full full-year gain give go grew grow
    grown growth had has have how in increase increased into is it its level make million much of on
    over overall paid pay percent percentage record recorded report reported rise rose shareholders
    shrink shrank spend spending spent stockholders tell than the their there to total up value
    versus vs was were what what's whole with year year's yearly years year-over-year
    december 31""".split()
)
COMPARISON = re.compile(
    r"\b(chang|compar|versus|vs\b|differen|grow|grew|increas|decreas|declin|ris|rose|fall|fell"
    r"|drop|shr[ai]nk|year-over-year)", re.I)
RATIO = re.compile(r"\b(as an? )?(percent(age)?|share|proportion|fraction|%) of\b", re.I)
REASON = re.compile(
    r"\b(why|reasons?|caus\w*|dr[io]ve[ns]?\w*|driving|because|explain\w*|due to|factors?)\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d\d\b")


@dataclass
class FactAnswer:
    text: str
    passages: list[dict]


def _filings() -> list[dict]:
    return [
        json.loads(p.with_suffix("").with_suffix(".json").read_text())
        for p in sorted(config.FILINGS_DIR.glob("*.facts.json"))
    ]


def _name_words(meta: dict) -> set[str]:
    words = set(re.findall(r"[a-z]+", meta["company"].lower())) - {"co", "corp", "inc", "the"}
    return words | {meta["ticker"].lower()}


def pick_filing(question: str, ticker: str | None, year: int | None) -> dict | None:
    """The newest matching filing, or None if the company is unclear."""
    filings = [f for f in _filings() if year is None or f["year"] == year]
    if ticker:
        filings = [f for f in filings if f["ticker"] == ticker.upper()]
    else:
        asked = set(re.findall(r"[a-z]+", question.lower()))
        generic = {"group", "health", "healthcare"}
        filings = [f for f in filings if asked & (_name_words(f) - generic)]
        if len({f["ticker"] for f in filings}) != 1:
            return None
    return max(filings, key=lambda f: f["year"], default=None)


def detect_ticker(question: str) -> str | None:
    """The one downloaded company a question names, if there is exactly one."""
    meta = pick_filing(question, None, None)
    return meta["ticker"] if meta else None


def parse(question: str, meta: dict) -> tuple[list[Metric], list[int], bool] | None:
    """Return (metrics, years, is_ratio), or None unless every word is understood."""
    text = question.lower().replace("\u2019", "'")
    if REASON.search(text):
        return None
    ratio = RATIO.search(text)
    is_ratio = ratio is not None
    # Blank words out at the same length, so positions still show their order.
    text = RATIO.sub(lambda m: " " * len(m.group()), text)
    found = []
    for metric in METRICS:
        pattern = rf"\b(?:{metric.pattern})(?![\w-])"
        match = re.search(pattern, text)
        if match:
            found.append((match.start(), metric))
            text = re.sub(pattern, lambda m: " " * len(m.group()), text)
    metrics = [metric for _, metric in sorted(found, key=lambda item: item[0])]
    if len(metrics) != (2 if is_ratio else 1):
        return None
    if ratio:
        # "X as a share of Y" and "what share of Y was X": Y follows the phrase.
        after = [metric for start, metric in sorted(found, key=lambda f: f[0]) if start > ratio.start()]
        if not after:
            return None
        metrics = [m for m in metrics if m is not after[0]] + [after[0]]

    asked = sorted({int(y) for y in YEAR.findall(text)})
    text = YEAR.sub(" ", text)
    words = {re.sub(r"'s?$", "", w) for w in re.findall(r"[a-z0-9][a-z0-9'-]*", text)}
    if words - FILLER - _name_words(meta):
        return None  # something here isn't understood, such as a product name

    years = asked or [meta["year"]]
    if len(years) == 1 and COMPARISON.search(question):
        years = [years[0] - 1, *years]
    if len(years) > 2:
        return None
    return metrics, years, is_ratio


def lookup(facts: dict, metric: Metric, year: int) -> tuple[Decimal, str] | None:
    """The full-year or year-end value, with the XBRL concept it came from."""
    year_ends = {
        entry["end"]
        for entry in facts.get("NetIncomeLoss", [])
        if _is_full_year(entry)
    }
    for concept in metric.concepts:
        values = {
            Decimal(str(entry["value"]))
            for entry in facts.get(concept, [])
            if entry["end"][:4] == str(year)
            and (_is_full_year(entry) if entry["start"] else entry["end"] in year_ends)
        }
        if len(values) == 1:  # never choose between conflicting values
            return values.pop(), concept
    return None


def revenue(meta: dict) -> float | None:
    """One filing's revenue in dollars, if it reports a standard figure."""
    facts = json.loads((config.FILINGS_DIR / f"{meta['doc_id']}.facts.json").read_text())
    metric = next(m for m in METRICS if m.label == "Revenue")
    found = lookup(facts, metric, meta["year"])
    return float(found[0]) if found else None


def _is_full_year(entry: dict) -> bool:
    if not entry["start"]:
        return False
    days = (date.fromisoformat(entry["end"]) - date.fromisoformat(entry["start"])).days
    return 350 <= days <= 380


def _round(value: Decimal, places: str) -> Decimal:
    return value.quantize(Decimal(places), ROUND_HALF_UP)


def show(value: Decimal, kind: str) -> str:
    sign = "-" if value < 0 else ""
    value = abs(value)
    if kind == "percent":
        return f"{sign}{_round(value * 100, '0.1')}%"
    if kind == "per_share":
        return f"{sign}${_round(value, '0.01'):,}"
    millions = value / 1_000_000
    places = "1" if millions == millions.to_integral() else "0.1"
    return f"{sign}${_round(millions, places):,} million"


def _describe_change(metric: Metric, years: list[int], values: list[Decimal]) -> str:
    old, new = values
    before, after = show(old, metric.kind), show(new, metric.kind)
    if old == new:
        return f"{metric.label} {metric.verb} {after} in both {years[0]} and {years[1]}"
    verb, noun = ("rose", "an increase") if new > old else ("fell", "a decrease")
    text = f"{metric.label} {verb} from {before} in {years[0]} to {after} in {years[1]}"
    size = abs(new - old)
    if metric.kind == "percent":
        return f"{text}, {noun} of {_round(size * 100, '0.1')} percentage points"
    text += f", {noun} of {show(size, metric.kind)}"
    # A percentage change is meaningless from zero or a negative starting point.
    return text + (f" ({_round(size / old * 100, '0.1')}%)" if old > 0 else "")


def answer(question: str, ticker: str | None = None, year: int | None = None) -> FactAnswer | None:
    meta = pick_filing(question, ticker, year)
    parsed = parse(question, meta) if meta else None
    if not parsed:
        return None
    metrics, years, is_ratio = parsed
    facts = json.loads((config.FILINGS_DIR / f"{meta['doc_id']}.facts.json").read_text())

    values, passages = {}, []
    for metric in metrics:
        for y in years:
            found = lookup(facts, metric, y)
            if found is None:
                return None  # not reported this way; let search try
            values[metric.label, y], concept = found
            passages.append(
                {
                    **meta,
                    "chunk_id": f"{meta['doc_id']}#{concept}-{y}",
                    "section": f"XBRL {concept}",
                    "text": f"{metric.label}, {y}: {show(found[0], metric.kind)}",
                }
            )

    if is_ratio:
        top, bottom = metrics
        if top.kind != "money" or bottom.kind != "money":
            return None
        parts = []
        for y in years:
            a, b = values[top.label, y], values[bottom.label, y]
            if b <= 0:
                return None
            parts.append(
                f"{_round(a / b * 100, '0.1')}% in {y} "
                f"({show(a, top.kind)} of {show(b, bottom.kind)})"
            )
        text = f"{top.label} as a percentage of {bottom.label.lower()} {top.verb} " + " and ".join(parts)
    elif len(years) == 2:
        metric = metrics[0]
        text = _describe_change(metric, years, [values[metric.label, y] for y in years])
    else:
        metric = metrics[0]
        text = f"{metric.label} {metric.verb} {show(values[metric.label, years[0]], metric.kind)} in {years[0]}"
    citations = "".join(f"[{n}]" for n in range(1, len(passages) + 1))
    return FactAnswer(f"{text}. {citations}", passages)
