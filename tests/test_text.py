from filings_rag.chunk import chunk_lines
from filings_rag.parse import html_to_lines

HTML = """<html><head><title>skip</title></head><body>
<ix:header><p>hidden xbrl</p></ix:header><div style="display:none">hidden div</div>
<div><span>I</span><span>tem 7. MD&amp;A</span></div>
<p>Revenue<br/>grew.</p>
<table><tr><td>Net income</td><td>$</td><td>1,234</td><td>(</td><td>5.6</td><td>)%</td></tr>
<tr><td></td></tr></table></body></html>"""


def test_parser_joins_spans_reads_tables_and_drops_hidden_text():
    assert html_to_lines(HTML) == [
        "Item 7. MD&A",
        "Revenue",
        "grew.",
        "Net income | $1,234 | (5.6)%",
    ]


def test_chunks_respect_size_and_keep_every_line():
    lines = [f"line {i} " + "word " * 10 for i in range(100)]
    lines = [line.strip() for line in lines] + ["long " * 200 + "end"]
    chunks = chunk_lines(lines, size=300, overlap=80)
    assert all(len(c["text"]) <= 300 for c in chunks)
    text = "\n".join(c["text"] for c in chunks)
    assert all(line in text for line in lines[:100])
    assert text.endswith("end")


def test_consecutive_chunks_overlap():
    chunks = chunk_lines([f"line number {i}" for i in range(30)], size=100, overlap=40)
    for a, b in zip(chunks, chunks[1:]):
        assert b["text"].split("\n")[0] in a["text"].split("\n")


def test_section_follows_headings():
    lines = ["Item 1A. Risk Factors", "risk " * 30, "Item 7 | MD&A", "sales " * 30]
    sections = [c["section"] for c in chunk_lines(lines, size=200, overlap=0)]
    assert sections[0] == "Item 1A"
    assert sections[-1] == "Item 7"
