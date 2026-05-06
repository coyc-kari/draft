"""Composable pre-retrieval processing pipeline."""

from __future__ import annotations


class PreRetrievalPipeline:
    def __init__(self, processors: list):
        self.processors = processors

    def run(self, query: str) -> list[str]:
        queries = [query]
        for processor in self.processors:
            next_queries: list[str] = []
            for q in queries:
                processed = processor.process(q)
                if isinstance(processed, list):
                    next_queries.extend(processed)
                else:
                    next_queries.append(processed)
            seen: set[str] = set()
            queries = []
            for item in next_queries:
                normalized = item.strip()
                if not normalized:
                    continue
                if normalized not in seen:
                    seen.add(normalized)
                    queries.append(normalized)
            if not queries:
                queries = [query]
        return queries
