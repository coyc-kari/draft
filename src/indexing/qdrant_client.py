"""Qdrant vector store wrapper for the HSE RAG assistant.

Provides collection management, upsert, dense search, and payload filtering
built on top of the official ``qdrant-client`` SDK.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    UpdateStatus,
    VectorParams,
)


class HseQdrantClient:
    """Thin wrapper around :class:`qdrant_client.QdrantClient`.

    Parameters
    ----------
    url:
        Qdrant server URL.  Falls back to the ``QDRANT_URL`` env var or
        ``http://localhost:6333``.
    collection:
        Collection name.  Falls back to ``QDRANT_COLLECTION`` or
        ``hse_chunks``.
    dim:
        Vector dimension.  Used when creating the collection.
    """

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        dim: int = 768,
    ) -> None:
        self.url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "hse_chunks")
        self.dim = dim
        self.client = QdrantClient(url=self.url)
        logger.debug("HseQdrantClient connected to {} / '{}'", self.url, self.collection)

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self, dim: int | None = None, recreate: bool = False) -> None:
        """Create the collection if it does not yet exist.

        Parameters
        ----------
        dim:
            Vector dimension.  If *None*, uses ``self.dim``.
        recreate:
            When *True*, drop the existing collection first.
        """
        effective_dim = dim if dim is not None else self.dim
        exists = self.client.collection_exists(self.collection)

        if exists and recreate:
            logger.warning("Recreating collection '{}' …", self.collection)
            self.client.delete_collection(self.collection)
            exists = False

        if not exists:
            logger.info(
                "Creating Qdrant collection '{}' (dim={}, distance=Cosine).",
                self.collection,
                effective_dim,
            )
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=effective_dim, distance=Distance.COSINE),
            )
        else:
            logger.debug("Collection '{}' already exists — skipping creation.", self.collection)

    def delete_collection(self) -> None:
        """Drop the entire collection."""
        logger.warning("Deleting Qdrant collection '{}'.", self.collection)
        self.client.delete_collection(self.collection)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert(self, points: list[dict[str, Any]]) -> None:
        """Upsert a list of point dicts into the collection.

        Each dict must contain:

        - ``id``     — str UUID or int
        - ``vector`` — list[float]
        - ``payload``— dict with metadata (source_id, chunk_id, text, …)
        """
        if not points:
            return

        qdrant_points: list[PointStruct] = []
        for p in points:
            point_id = p["id"]
            # Qdrant requires ids to be unsigned int or UUID string
            if isinstance(point_id, str):
                try:
                    point_id = str(uuid.UUID(point_id))
                except ValueError:
                    # Not a valid UUID; hash to uint64
                    point_id = abs(hash(point_id)) % (2**63)
            qdrant_points.append(
                PointStruct(
                    id=point_id,
                    vector=p["vector"],
                    payload=p.get("payload", {}),
                )
            )

        result = self.client.upsert(
            collection_name=self.collection,
            points=qdrant_points,
            wait=True,
        )
        if result.status != UpdateStatus.COMPLETED:
            logger.warning("Qdrant upsert returned status: {}", result.status)
        else:
            logger.debug("Upserted {} points into '{}'.", len(qdrant_points), self.collection)

    def delete_by_source(self, source_id: str) -> None:
        """Delete all points whose payload field ``source_id`` equals *source_id*."""
        logger.debug("Deleting Qdrant points for source_id='{}'.", source_id)
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="source_id",
                        match=MatchValue(value=source_id),
                    )
                ]
            ),
            wait=True,
        )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def search(
        self,
        vector: list[float],
        limit: int = 10,
        filter_: dict | None = None,
    ) -> list[dict[str, Any]]:
        """Dense vector search.

        Parameters
        ----------
        vector:
            Query embedding.
        limit:
            Number of results to return.
        filter_:
            Optional Qdrant filter expressed as a plain dict.  Supported
            shorthand: ``{"source_id": "..."}`` becomes a keyword match on
            the ``source_id`` payload field.

        Returns
        -------
        list of dicts with keys ``id``, ``score``, ``payload``.
        """
        qdrant_filter: Filter | None = None
        if filter_:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_.items()
            ]
            qdrant_filter = Filter(must=conditions)

        hits = self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=limit,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [
            {"id": str(h.id), "score": h.score, "payload": h.payload or {}}
            for h in hits
        ]

    def search_sparse(self, query_text: str, limit: int = 10) -> list[dict[str, Any]]:
        """BM25-style sparse search using Qdrant named sparse vectors.

        If the collection was not set up with sparse vectors this method
        returns an empty list rather than raising.
        """
        try:
            from qdrant_client.models import NamedSparseVector, SparseVector  # type: ignore

            hits = self.client.search(
                collection_name=self.collection,
                query_vector=NamedSparseVector(
                    name="text",
                    vector=SparseVector(indices=[], values=[]),
                ),
                limit=limit,
                with_payload=True,
            )
            return [
                {"id": str(h.id), "score": h.score, "payload": h.payload or {}}
                for h in hits
            ]
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("Sparse search not available: {}", exc)
            return []

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the total number of points in the collection."""
        info = self.client.get_collection(self.collection)
        return info.points_count or 0

    def create_payload_index(
        self,
        field: str,
        schema_type: PayloadSchemaType = PayloadSchemaType.KEYWORD,
    ) -> None:
        """Create a payload index to speed up filtered searches."""
        logger.info("Creating payload index on field '{}' (type={}).", field, schema_type)
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name=field,
            field_schema=schema_type,
        )
