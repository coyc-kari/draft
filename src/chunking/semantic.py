import re
from typing import Optional
import logging

from .base import BaseChunker, Chunk

logger = logging.getLogger(__name__)

class SemanticChunker(BaseChunker):
    """
    Разбивает текст в точках падения cosine-сходства между эмбеддингами
    соседних предложений.
    Использует лёгкую мультиязычную модель MiniLM.
    """

    _DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(
        self,
        threshold: float = 0.3,
        min_chunk_size: int = 100,
        max_chunk_size: Optional[int] = None,
        model: Optional[str] = None,
    ):
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size if max_chunk_size and max_chunk_size > 0 else None
        self._model = None
        self._use_model = False
        self._model_name = model or self._DEFAULT_MODEL
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self._use_model = True
        except Exception as exc:
            # Конфликты окружения (pyarrow/datasets и т.п.) в ноутбуках встречаются часто.
            # В таком случае переключаемся на лексическое сходство.
            logger.warning(
                "SemanticChunker could not load model '%s' (%s); using lexical fallback",
                self._model_name,
                exc,
            )

    def split(self, page) -> list[Chunk]:
        text: str = page.text or ""
        meta: dict = getattr(page, "metadata", {})
        fragments = self._split_text(text)
        return self._make_chunks(fragments, meta)

    def _split_text(self, text: str) -> list[str]:
        sentences = self._sentence_tokenize(text)
        if len(sentences) <= 1:
            return [text] if text.strip() else []

        if self._use_model and self._model is not None:
            import numpy as np

            embeddings = self._model.encode(sentences, batch_size=64, show_progress_bar=False)

            # Cosine-сходство между соседними предложениями
            def cosine(a, b):
                denom = (np.linalg.norm(a) * np.linalg.norm(b))
                return float(np.dot(a, b) / denom) if denom else 1.0

            similarities = [
                cosine(embeddings[i], embeddings[i + 1])
                for i in range(len(embeddings) - 1)
            ]
        else:
            similarities = [
                self._lexical_similarity(sentences[i], sentences[i + 1])
                for i in range(len(sentences) - 1)
            ]

        # Разбиваем там, где сходство ниже порога
        fragments: list[str] = []
        current: list[str] = [sentences[0]]
        for i, sim in enumerate(similarities):
            if sim < self.threshold:
                fragment = " ".join(current).strip()
                if len(fragment) >= self.min_chunk_size:
                    fragments.append(fragment)
                    current = []
                # Иначе оставляем текущий текст и склеиваем со следующим чанком.
            current.append(sentences[i + 1])

        if current:
            tail = " ".join(current).strip()
            if tail:
                fragments.append(tail)

        if self.max_chunk_size is not None:
            fragments = self._enforce_max_chunk_size(fragments)

        return fragments

    def _enforce_max_chunk_size(self, fragments: list[str]) -> list[str]:
        """
        Применяет ограничение максимального размера чанка.
        Сначала пытается разбивать по предложениям, а если отдельное
        предложение слишком длинное — режет по символам с привязкой к словам.
        """
        assert self.max_chunk_size is not None
        limited: list[str] = []
        max_size = self.max_chunk_size

        for fragment in fragments:
            if len(fragment) <= max_size:
                limited.append(fragment)
                continue
            limited.extend(self._split_fragment_by_limit(fragment, max_size))
        return limited

    def _split_fragment_by_limit(self, fragment: str, max_size: int) -> list[str]:
        """Разбивает длинный фрагмент на части не длиннее max_size."""
        sentences = self._sentence_tokenize(fragment)
        if not sentences:
            return []

        out: list[str] = []
        current = ""
        for sentence in sentences:
            if len(sentence) > max_size:
                if current.strip():
                    out.append(current.strip())
                    current = ""
                out.extend(self._hard_char_split(sentence, max_size))
                continue

            candidate = sentence if not current else f"{current} {sentence}"
            if len(candidate) <= max_size:
                current = candidate
            else:
                if current.strip():
                    out.append(current.strip())
                current = sentence

        if current.strip():
            out.append(current.strip())
        return out

    @staticmethod
    def _hard_char_split(text: str, max_size: int) -> list[str]:
        """
        Жёстко режет текст по символам, стараясь ставить границу
        на пробел или перенос строки.
        """
        parts: list[str] = []
        start = 0
        length = len(text)
        while start < length:
            end = min(start + max_size, length)
            if end < length and text[end] not in (" ", "\n"):
                snap = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
                if snap > start:
                    end = snap
            piece = text[start:end].strip()
            if piece:
                parts.append(piece)
            start = end
        return parts

    @staticmethod
    def _sentence_tokenize(text: str) -> list[str]:
        # Простой rule-based токенизатор для ru+en.
        raw = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in raw if s.strip()]

    @staticmethod
    def _lexical_similarity(a: str, b: str) -> float:
        tokens_a = set(re.findall(r"\w+", a.lower()))
        tokens_b = set(re.findall(r"\w+", b.lower()))
        if not tokens_a and not tokens_b:
            return 1.0
        union = tokens_a | tokens_b
        if not union:
            return 0.0
        return len(tokens_a & tokens_b) / len(union)
