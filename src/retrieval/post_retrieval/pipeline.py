"""Composable post-retrieval pipeline."""

from __future__ import annotations

from src.retrieval.base import RetrievalResult


class PostRetrievalPipeline:
    def __init__(self, processors: list):
        self.processors = processors

    def run(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        items = results
        for processor in self.processors:
            items = processor.process(query, items)
        return items
