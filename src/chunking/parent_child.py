from .base import BaseChunker, Chunk


class ParentChildChunker(BaseChunker):
    """
    Двухуровневая иерархия:
      - parent-чанки (крупные, ~800-1200 символов) сохраняются в PostgreSQL
        для расширенного контекста LLM;
      - child-чанки (мелкие, ~200-300 символов) индексируются в Qdrant
        для точного retrieval.

    Для явного разделения уровней:
      - split_parent() возвращает только parent-чанки;
      - split_child() возвращает только child-чанки;
      - split_with_parents() возвращает (parent_chunks, child_chunks);
      - split() оставлен как алиас split_child() для совместимости.
    """

    def __init__(
        self,
        parent_size: int = 1000,
        child_size: int = 250,
        parent_overlap: int = 100,
        child_overlap: int = 25,
    ):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=parent_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )

    def split_with_parents(self, page) -> tuple[list[Chunk], list[Chunk]]:
        text: str = page.text or ""
        meta: dict = getattr(page, "metadata", {})

        parent_texts = self._parent_splitter.split_text(text)
        parent_chunks: list[Chunk] = []
        child_chunks: list[Chunk] = []
        parent_total = len(parent_texts)

        for p_idx, p_text in enumerate(parent_texts):
            if not p_text.strip():
                continue
            p_meta = dict(meta)
            p_meta.update({"chunk_index": p_idx, "chunk_total": parent_total, "chunk_char_count": len(p_text)})
            parent_chunk = Chunk(
                text=p_text,
                index=p_idx,
                total=parent_total,
                metadata=p_meta,
                chunk_type="parent",
            )
            parent_chunks.append(parent_chunk)

            child_texts = self._child_splitter.split_text(p_text)
            child_total = len(child_texts)
            for c_idx, c_text in enumerate(child_texts):
                if not c_text.strip():
                    continue
                c_meta = dict(meta)
                c_meta.update({
                    "chunk_index": c_idx,
                    "chunk_total": child_total,
                    "chunk_char_count": len(c_text),
                    "parent_chunk_id": parent_chunk.chunk_id,
                })
                child_chunks.append(
                    Chunk(
                        text=c_text,
                        index=c_idx,
                        total=child_total,
                        metadata=c_meta,
                        chunk_type="child",
                        parent_id=parent_chunk.chunk_id,
                    )
                )

        return parent_chunks, child_chunks

    def split_parent(self, page) -> list[Chunk]:
        """Возвращает только parent-чанки."""
        parents, _ = self.split_with_parents(page)
        return parents

    def split_child(self, page) -> list[Chunk]:
        """Возвращает только child-чанки."""
        _, children = self.split_with_parents(page)
        return children

    def split(self, page) -> list[Chunk]:
        """Алиас split_child() для обратной совместимости."""
        return self.split_child(page)
