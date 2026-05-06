"""Base dataclasses and abstract interfaces for the retrieval subsystem."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievalResult:
    """Represents a single retrieved chunk with its metadata and scores."""

    chunk_id: str
    text: str
    score: float
    source_id: str
    chunk_type: str = "single"  # single | parent | child
    parent_chunk_id: Optional[str] = None
    original_score: Optional[float] = None  # score before boosting / reranking
    rank: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class BaseRetriever(ABC):
    """Abstract base class for all retrievers."""

    @abstractmethod
    def retrieve(self, query: str, limit: int = 10) -> list[RetrievalResult]:
        """Retrieve relevant chunks for the given query.

        Args:
            query: Search query string.
            limit: Maximum number of results to return.

        Returns:
            List of RetrievalResult sorted by descending relevance score.
        """
        ...
