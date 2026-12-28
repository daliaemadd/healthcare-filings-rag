"""Web app and JSON API."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, facts, index, rag

log = logging.getLogger("filings_rag")
NAMES = {"CVS": "CVS Health", "HCA": "HCA Healthcare", "LLY": "Eli Lilly", "PFE": "Pfizer", "UNH": "UnitedHealth"}
WEB = Path(__file__).parent / "web"
one_at_a_time = threading.Lock()  # searching and generating are heavy on a small machine


def warm_up() -> None:
    """Load the search model before the first visitor needs it."""
    try:
        with one_at_a_time:
            index.search("warm up")
    except (SystemExit, Exception):
        log.exception("Warm-up failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if config.EMBED_PROVIDER == "onnx":
        threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Healthcare Filings RAG", version="0.1.0", lifespan=lifespan)


class Limits:
    """Keeps a public demo from being overused. Counts reset if the app restarts."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.visits: dict[str, deque] = defaultdict(deque)
        self.day, self.model_answers = date.today(), 0

    def allow_visitor(self, visitor: str) -> bool:
        now = time.time()
        with self.lock:
            for key in [k for k, v in self.visits.items() if v[-1] < now - 3600]:
                del self.visits[key]
            recent = self.visits[visitor]
            while recent and recent[0] < now - 3600:
                recent.popleft()
            if len(recent) >= config.QUESTIONS_PER_HOUR:
                return False
            recent.append(now)
            return True

    def take_model_answer(self) -> bool:
        with self.lock:
            if self.day != date.today():
                self.day, self.model_answers = date.today(), 0
            if self.model_answers >= config.MODEL_ANSWERS_PER_DAY:
                return False
            self.model_answers += 1
            return True


limits = Limits()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    company: str | None = Field(default=None, pattern=r"^[A-Za-z.\-]{1,10}$")


def passage_link(passage: dict) -> str:
    """Link to the filing, asking the browser to scroll to the passage."""
    phrase = None
    lines = passage["text"].split("\n")
    prose = next((l for l in lines if " | " not in l and len(l) > 40), None)
    figure = re.search(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+", passage["text"])
    if prose and not passage["section"].startswith("XBRL"):  # that wording is ours, not the filing's
        phrase = " ".join(prose.lstrip("\u2022\u25e6 ").split()[:8])
    elif figure:
        phrase = figure.group()
    if not phrase:
        return passage["url"]
    return f"{passage['url']}#:~:text={quote(phrase, safe='').replace('-', '%2D')}"


def to_json(question: str, company: str | None, answer: rag.Answer) -> dict:
    return {
        "question": question,
        "company": company,
        "answer": answer.text,
        "source": answer.source,
        "warnings": answer.warnings,
        "passages": [
            {
                "n": n,
                "company": p["company"],
                "year": p["year"],
                "place": p.get("context") or p["section"],
                "text": p["text"],
                "link": passage_link(p),
                "cited": n in answer.cited,
            }
            for n, p in enumerate(answer.passages, 1)
        ],
    }


def saved_examples() -> list[dict]:
    path = config.DEMO_DIR / "examples.json"
    return json.loads(path.read_text()) if path.exists() else []


def visitor_id(request: Request) -> str:
    # Forwarded addresses can be faked, so MODEL_ANSWERS_PER_DAY is the real cap.
    forwarded = request.headers.get("x-forwarded-for", "")
    if config.TRUST_PROXY and forwarded:
        return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if not request.url.path.startswith(("/docs", "/openapi")):
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/info")
def info() -> dict:
    model = {
        "ollama": config.LLM_MODEL,
        "anthropic": config.ANTHROPIC_MODEL,
    }.get(config.LLM_PROVIDER)
    return {
        "model": model,
        "companies": [
            {"ticker": f["ticker"], "name": NAMES.get(f["ticker"], f["company"]), "year": f["year"],
             "revenue": facts.revenue(f)}
            for f in facts._filings()
        ],
        "examples": [{"question": e["question"], "source": e["source"]} for e in saved_examples()],
    }


@app.post("/api/ask")
def ask(body: Question, request: Request) -> dict:
    question = " ".join(body.question.split())
    company = body.company.upper() if body.company else None
    for example in saved_examples():
        if question == example["question"] and company in (None, example["company"]):
            return {**example, "saved": True}

    if not limits.allow_visitor(visitor_id(request)):
        raise HTTPException(429, "You've reached the hourly question limit. Try an example, or come back later.")
    known = {f["ticker"] for f in facts._filings()}
    company = company or facts.detect_ticker(question)
    if company is None:
        raise HTTPException(400, "Choose a company, or name one of them in your question.")
    if company not in known:
        raise HTTPException(400, "That company isn't in this demo.")

    exact = facts.answer(question, ticker=company) if config.USE_FACTS else None
    if exact is None and config.LLM_PROVIDER != "none" and not limits.take_model_answer():
        raise HTTPException(429, "The demo has used today's AI answers. Examples and standard figures still work.")
    try:
        if exact:
            answer = rag.ask(question, ticker=company)
        else:
            with one_at_a_time:
                answer = rag.ask(question, ticker=company)
    # The pipeline reports problems with SystemExit, which must not stop the server.
    except (SystemExit, Exception):
        log.exception("Question failed")
        raise HTTPException(503, "Something went wrong answering that. Please try again.") from None
    return {**to_json(question, company, answer), "saved": False}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
