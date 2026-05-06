"""MMR-like diversity filter."""

from __future__ import annotations

import re

from src.retrieval.base import RetrievalResult
from src.retrieval.post_retrieval.base import BasePostProcessor


class MMRFilter(BasePostProcessor):
    def __init__(self, lambda_param: float = 0.7):
        self.lambda_param = lambda_param

    def process(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        selected: list[RetrievalResult] = []
        remaining = list(results)

        while remaining:
            if not selected:
                best = max(remaining, key=lambda r: r.score)
                selected.append(best)
                remaining.remove(best)
                continue

            best_item = None
            best_score = float("-inf")
            for candidate in remaining:
                relevance = candidate.score
                diversity_penalty = max(
                    (self._token_overlap(candidate.text, s.text) for s in selected),
                    default=0.0,
                )
                mmr = self.lambda_param * relevance - (1.0 - self.lambda_param) * diversity_penalty
                if mmr > best_score:
                    best_score = mmr
                    best_item = candidate
            if best_item is None:
                break
            selected.append(best_item)
            remaining.remove(best_item)
        return selected

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        ta = set(re.findall(r"[A-Za-zА-Яа-я0-9_-]+", a.lower()))
        tb = set(re.findall(r"[A-Za-zА-Яа-я0-9_-]+", b.lower()))
        if not ta or not tb:
            return 0.0
        return len(ta.intersection(tb)) / max(len(ta), len(tb))
