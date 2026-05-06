"""Query expansion with lightweight keyword extraction."""

from __future__ import annotations

import re

from src.retrieval.pre_retrieval.base import BaseQueryProcessor


class QueryExpansionProcessor(BaseQueryProcessor):
    """Expands query with extracted keyword tails."""

    _stopwords = {
        "и",
        "в",
        "на",
        "по",
        "с",
        "к",
        "для",
        "что",
        "как",
        "где",
        "когда",
        "или",
        "the",
        "a",
        "an",
        "to",
        "of",
        "for",
    }

    def process(self, query: str) -> str:
        tokens = re.findall(r"[A-Za-zА-Яа-я0-9_-]+", query.lower())
        keywords = [t for t in tokens if len(t) > 3 and t not in self._stopwords]
        if not keywords:
            return query
        tail = " ".join(dict.fromkeys(keywords))
        return f"{query} {tail}".strip()
