"""Split a filing into chunks.

fixed: overlapping, roughly fixed-size chunks that ignore layout (the baseline).
structured: follows items, headings, paragraphs and tables. Each chunk records
the headings above it, and a split table repeats its column headers.
"""
from __future__ import annotations

import re
from collections import Counter

from . import config

HEADING = re.compile(r"^item\s+(\d{1,2}[ABC]?)\b", re.I)


def _split_long(line: str, limit: int) -> list[str]:
    parts, current = [], ""
    for word in line.split(" "):
        if current and len(current) + 1 + len(word) > limit:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    return parts + [current]


def _finish(lines: list[tuple[str, str]]) -> dict:
    sizes = Counter()
    for text, section in lines:
        sizes[section] += len(text)
    return {
        "text": "\n".join(text for text, _ in lines),
        "section": sizes.most_common(1)[0][0],  # section covering most of the chunk
    }


def chunk_lines(
    lines: list[str],
    size: int = config.CHUNK_CHARS,
    overlap: int = config.OVERLAP_CHARS,
) -> list[dict]:
    section = "Front matter"
    chunks: list[dict] = []
    current: list[tuple[str, str]] = []
    length = 0
    for line in lines:
        heading = HEADING.match(line)
        if heading and len(line) < 150:
            section = f"Item {heading.group(1).upper()}"
        for piece in _split_long(line, size):
            if current and length + len(piece) + 1 > size:
                chunks.append(_finish(current))
                # Carry the last few whole lines over, if they fit.
                kept, kept_length = [], 0
                for item in reversed(current):
                    cost = len(item[0]) + 1
                    if kept_length + cost > overlap:
                        break
                    kept.insert(0, item)
                    kept_length += cost
                if kept_length + len(piece) + 1 > size:
                    kept, kept_length = [], 0
                current, length = kept, kept_length
            current.append((piece, section))
            length += len(piece) + 1
    if current:
        chunks.append(_finish(current))
    return chunks


PAGE_FURNITURE = re.compile(r"^(\d{1,3}|table of contents)$", re.I)
NOT_A_HEADING = re.compile(r"^(\W|(for the )?(fiscal )?years? ended|in millions|as of|at december)", re.I)
SENTENCE_END = re.compile(r"(?<=[.;]) (?=[A-Z(\u201c])")


def _is_row(line: str) -> bool:
    return " | " in line


def _is_heading(line: str) -> bool:
    return (
        4 <= len(line) <= 100
        and line[-1] not in ".:;,"
        and line[0].isupper()
        and not NOT_A_HEADING.match(line)
    )


def _is_column_header(line: str) -> bool:
    """A row such as "In millions | 2024 | 2023", with no figures in it."""
    without_years = re.sub(r"\b(19|20)\d\d\b", "", line)
    return _is_row(line) and not re.search(r"\d", without_years)


def _split_paragraph(line: str, size: int) -> list[str]:
    if len(line) <= size * 1.5:
        return [line]
    parts, current = [], ""
    for sentence in SENTENCE_END.split(line):
        for piece in _split_long(sentence, size):
            if current and len(current) + 1 + len(piece) > size:
                parts.append(current)
                current = piece
            else:
                current = f"{current} {piece}" if current else piece
    return parts + [current]


def chunk_structured(lines: list[str], size: int = config.STRUCTURED_CHARS) -> list[dict]:
    lines = [line for line in lines if not PAGE_FURNITURE.match(line)]
    section, headings = "Front matter", []
    chunks: list[dict] = []
    current: list[str] = []
    columns: list[str] = []  # column headers of the table being read
    start_section, start_headings = section, []

    def flush():
        nonlocal current
        if any(line not in columns for line in current):
            context = " > ".join([start_section, *start_headings])
            chunks.append(
                {"text": "\n".join(current), "section": start_section, "context": context}
            )
        current = []

    in_table = False
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        length = sum(len(c) + 1 for c in current)
        # Some filings lay item headings out as a table row.
        item = HEADING.match(line) if len(line) < 150 else None
        if _is_row(line) and not item:
            if not in_table:
                columns = []
                in_table = True
            if length + len(line) > size and length > sum(len(c) + 1 for c in columns):
                flush()
                start_section, start_headings = section, list(headings)
                current = list(columns)
            if _is_column_header(line) and len(columns) < 3:
                columns.append(line)
            current += _split_paragraph(line, size)
            continue

        # Short labels such as "Costs and expenses:" sit inside tables.
        if in_table and not item and _is_row(next_line) and len(line) <= 80:
            current.append(line)
            continue
        in_table = False
        if item:
            flush()
            columns = []
            section, headings = f"Item {item.group(1).upper()}", []
        elif _is_heading(line):
            # Keep runs of headings together; otherwise start a new chunk.
            if length > size / 3:
                flush()
                columns = []
            headings = [*headings, line][-2:]
            if all(_is_heading(c) or HEADING.match(c) for c in current):
                start_section, start_headings = section, list(headings)
        if not current:
            start_section, start_headings = section, list(headings)
        for piece in _split_paragraph(line, size):
            if current and sum(len(c) + 1 for c in current) + len(piece) > size:
                flush()
                columns = []
                start_section, start_headings = section, list(headings)
            current.append(piece)
    flush()
    return chunks


def make_chunks(lines: list[str]) -> list[dict]:
    if config.CHUNKING == "structured":
        return chunk_structured(lines)
    if config.CHUNKING == "fixed":
        return [{**chunk, "context": ""} for chunk in chunk_lines(lines)]
    raise SystemExit(f"Unknown CHUNKING: {config.CHUNKING!r}")
