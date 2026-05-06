"""Abstract base class for pre-retrieval query processors."""

from abc import ABC, abstractmethod


class BaseQueryProcessor(ABC):
    """Base interface for all query pre-processors."""

    @abstractmethod
    def process(self, query: str) -> str | list[str]:
        """Transform a query.

        Args:
            query: Original user query.

        Returns:
            A single transformed query string, or a list of query strings
            (e.g. multi-query expansion).
        """
        ...

    @property
    def name(self) -> str:
        """Human-readable name of the processor."""
        return self.__class__.__name__
