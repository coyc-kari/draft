from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4


@dataclass
class Chunk:
    text: str
    index: int
    total: int
    metadata: dict = field(default_factory=dict)
    chunk_type: str = "single"   # значения: "single" | "parent" | "child"
    parent_id: Optional[str] = None
    chunk_id: str = field(default_factory=lambda: str(uuid4()))

    def char_count(self) -> int:
        return len(self.text)

    def __repr__(self) -> str:
        return (
            f"Chunk(#{self.index}/{self.total}, type={self.chunk_type}, "
            f"chars={self.char_count()}, id={self.chunk_id[:8]})"
        )


class BaseChunker(ABC):
    """Абстрактный базовый класс для всех стратегий чанкинга."""

    @abstractmethod
    def split(self, page) -> list[Chunk]:
        """
        Разбивает страницу (ScrapedPage или ParsedDocument) на чанки.
        Метод не должен писать данные в БД или Qdrant.
        """

    def preview(self, page, n: int = 5) -> list[Chunk]:
        """Возвращает первые n чанков без побочных эффектов (для Admin UI)."""
        return self.split(page)[:n]

    # Общий helper: сборка объектов Chunk из списка текстовых фрагментов

    @staticmethod
    def _make_chunks(
        texts: list[str],
        page_metadata: dict,
        chunk_type: str = "single",
        parent_id: Optional[str] = None,
    ) -> list[Chunk]:
        total = len(texts)
        chunks: list[Chunk] = []
        for i, text in enumerate(texts):
            if not text.strip():
                continue
            meta = dict(page_metadata)
            meta["chunk_index"] = i
            meta["chunk_total"] = total
            meta["chunk_char_count"] = len(text)
            chunks.append(
                Chunk(
                    text=text,
                    index=i,
                    total=total,
                    metadata=meta,
                    chunk_type=chunk_type,
                    parent_id=parent_id,
                )
            )
        # Корректируем total после фильтрации пустых фрагментов
        real_total = len(chunks)
        for c in chunks:
            c.total = real_total
        return chunks
