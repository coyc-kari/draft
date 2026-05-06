from .base import BaseChunker, Chunk


class RecursiveChunker(BaseChunker):
    """
    Разбивает текст по иерархии разделителей с помощью
    LangChain RecursiveCharacterTextSplitter.
    Разделители по умолчанию: абзац → строка → предложение → слово.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 100,
        separators: list[str] | None = None,
    ):
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        _separators = separators or ["\n\n", "\n", ". ", " "]
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=_separators,
            length_function=len,
        )

    def split(self, page) -> list[Chunk]:
        text: str = page.text or ""
        meta: dict = getattr(page, "metadata", {})
        fragments = self._splitter.split_text(text)
        return self._make_chunks(fragments, meta)
