"""Abstract base class for all embedding models used in the HSE RAG assistant."""

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Interface every embedder must implement.

    Subclasses provide model-specific prefix logic, batching, and device
    placement; callers only need to know this interface.
    """

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single passage/document text and return a float vector."""
        ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of passage/document texts. Returns a list of vectors."""
        ...

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the dimensionality of the produced embeddings."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a query string.

        Some models (e.g. E5) use a different prefix for queries vs. passages.
        The default implementation delegates to :meth:`embed`.
        """
        return self.embed(query)
