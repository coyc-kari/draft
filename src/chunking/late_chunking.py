import logging
from typing import Optional

from .base import BaseChunker, Chunk

logger = logging.getLogger(__name__)
Window = tuple[str, int, int]  # (текст окна, start, end)


class LateChunkingChunker(BaseChunker):
    """
    Late chunking по подходу Jina AI (2024): сначала эмбеддим весь документ
    long-context моделью, получаем эмбеддинги токенов с глобальным контекстом,
    затем усредняем токенные эмбеддинги внутри фиксированных окон текста,
    чтобы получить контекстно-обогащённые векторы чанков.

    В возвращаемых Chunk в metadata записывается ключ `embedding`
    с усреднённым вектором (list[float]) — готово к прямому upsert.

    Требует модель с большим контекстным окном (например,
    jinaai/jina-embeddings-v2-base-en, до 8192 токенов).
    Если токенизатор не поддерживает return_offsets_mapping,
    используется fallback.
    """

    def __init__(
        self,
        model: str = "jinaai/jina-embeddings-v2-base-en",
        max_tokens: int = 8192,
        chunk_size: int = 512,
        allow_fallback: bool = True,
    ):
        self.model_name = model
        self.max_tokens = max_tokens
        self.chunk_size = chunk_size
        self.allow_fallback = allow_fallback
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self._model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)
            logger.info("LateChunkingChunker: loaded %s", self.model_name)
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"LateChunkingChunker could not load model '{self.model_name}' and fallback is disabled: {exc}"
                ) from exc
            logger.warning("LateChunkingChunker: could not load %s (%s); will use fallback", self.model_name, exc)
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    def split(self, page) -> list[Chunk]:
        self._load()
        text: str = page.text or ""
        meta: dict = getattr(page, "metadata", {})

        if not text.strip():
            return []

        # Сначала разбиваем текст на окна
        windows = self._window_split(text)
        if not windows:
            return []

        try:
            embeddings = self._late_embed(text, windows)
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"LateChunkingChunker embedding failed and fallback is disabled: {exc}"
                ) from exc
            logger.warning("Late chunking embedding failed: %s; falling back to plain split", exc)
            embeddings = [None] * len(windows)

        chunks: list[Chunk] = []
        total = len(windows)
        for i, ((window_text, _, _), emb) in enumerate(zip(windows, embeddings)):
            c_meta = dict(meta)
            c_meta.update({"chunk_index": i, "chunk_total": total, "chunk_char_count": len(window_text)})
            if emb is not None:
                c_meta["embedding"] = emb if isinstance(emb, list) else emb.tolist()
            chunks.append(Chunk(text=window_text, index=i, total=total, metadata=c_meta))
        return chunks

    def _window_split(self, text: str) -> list[Window]:
        """Разбивает текст на фиксированные окна и возвращает (text, start, end)."""
        windows: list[Window] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text) and text[end] not in (" ", "\n"):
                snap = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
                if snap > start:
                    end = snap
            w = text[start:end].strip()
            if w:
                windows.append((w, start, end))
            start = end
        return windows

    def _late_embed(self, full_text: str, windows: list[Window]) -> list[Optional[list]]:
        """
        Кодирует полный документ, затем усредняет токенные эмбеддинги
        для каждого окна. Возвращает один вектор на окно.
        """
        import torch

        if not hasattr(self._model, "forward"):
            # Резервный путь через SentenceTransformer — без контекста late-chunking.
            return [None] * len(windows)

        tokenizer = self._tokenizer
        inputs = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
            return_offsets_mapping=True,
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()

        with torch.no_grad():
            outputs = self._model(**inputs)

        # token_embeddings: [1, seq_len, hidden]
        token_embeddings = outputs.last_hidden_state[0]  # [seq_len, hidden]

        result = []
        for _, w_start, w_end in windows:
            # Собираем индексы токенов, пересекающих текущее окно
            indices = [
                i for i, (ts, te) in enumerate(offset_mapping)
                if te > w_start and ts < w_end
            ]
            if not indices:
                result.append(None)
                continue
            vecs = token_embeddings[indices]
            avg = vecs.mean(dim=0).cpu().numpy()
            result.append(avg.tolist())
        return result
