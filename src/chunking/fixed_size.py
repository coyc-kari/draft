from .base import BaseChunker, Chunk


class FixedSizeChunker(BaseChunker):
    """
    Разбивает текст на окна фиксированного размера в символах с overlap.
    Границы по возможности ставятся на пробел или перенос строки,
    чтобы не резать слова.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 100):
        if overlap >= chunk_size:
            raise ValueError("overlap должен быть меньше chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, page) -> list[Chunk]:
        text: str = page.text or ""
        meta: dict = getattr(page, "metadata", {})
        fragments = self._split_text(text)
        return self._make_chunks(fragments, meta)

    def _split_text(self, text: str) -> list[str]:
        fragments: list[str] = []
        start = 0
        length = len(text)

        while start < length:
            end = min(start + self.chunk_size, length)
            # Подтягиваем конец к границе слова (не режем середину слова)
            if end < length and text[end] not in (" ", "\n"):
                # Ищем безопасную точку разбиения назад
                snap = text.rfind(" ", start, end)
                snap_nl = text.rfind("\n", start, end)
                snap = max(snap, snap_nl)
                if snap > start:
                    end = snap
            fragment = text[start:end].strip()
            if fragment:
                fragments.append(fragment)
            # Двигаемся от фактического конца чанка, а не фиксированным шагом.
            # start + 1 гарантирует прогресс даже в краевых случаях.
            start = max(end - self.overlap, start + 1)

        return fragments
