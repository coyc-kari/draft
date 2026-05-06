"""Simple lexical reranker fallback."""

from __future__ import annotations

import re

from src.retrieval.base import RetrievalResult
from src.retrieval.post_retrieval.base import BasePostProcessor


class Reranker(BasePostProcessor):
    def __init__(self, top_n: int = 5):
        self.top_n = top_n

    def process(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        q_tokens = set(re.findall(r"[A-Za-zА-Яа-я0-9_-]+", query.lower()))
        rescored: list[RetrievalResult] = []
        for item in results:
            t_tokens = set(re.findall(r"[A-Za-zА-Яа-я0-9_-]+", item.text.lower()))
            overlap = len(q_tokens.intersection(t_tokens))
            item.original_score = item.score
            item.score = item.score + 0.05 * overlap
            rescored.append(item)
        rescored.sort(key=lambda x: x.score, reverse=True)
        if self.top_n > 0:
            return rescored[: self.top_n]
        return rescored
