"""Base interface for post-retrieval processors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.retrieval.base import RetrievalResult


class BasePostProcessor(ABC):
    @abstractmethod
    def process(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        ...
