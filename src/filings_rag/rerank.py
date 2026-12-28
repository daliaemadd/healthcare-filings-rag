"""Reorder passages with a small model that reads question and passage together."""
from __future__ import annotations

from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder

    # CPU leaves the Mac's shared graphics memory to Ollama.
    return CrossEncoder(config.RERANK_MODEL, max_length=512, device="cpu")


def rerank(query: str, passages: list[dict]) -> list[dict]:
    if not passages:
        return []
    scores = _model().predict([(query, p["search_text"]) for p in passages])
    order = sorted(range(len(passages)), key=lambda i: -scores[i])
    return [passages[i] for i in order]
