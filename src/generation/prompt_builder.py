"""Prompt builder — формирует system/user сообщения для LLM."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.retrieval.dense_retriever import RetrievalResult


class PromptBuilder:
    DEFAULT_SYSTEM = (
        "Ты — помощник студентов НИУ ВШЭ. Отвечай только на основе предоставленного контекста.\n"
        "Если ответа нет в контексте — скажи об этом явно. Будь точен и краток.\n\n"
        "Контекст:\n{context}"
    )
    DEFAULT_USER_TEMPLATE = "Вопрос: {question}"

    def __init__(
        self,
        system_prompt: str | None = None,
        user_template: str | None = None,
        show_sources: bool = True,
        no_answer_phrase: str = "Информация не найдена в базе знаний.",
    ):
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM
        self.user_template = user_template or self.DEFAULT_USER_TEMPLATE
        self.show_sources = show_sources
        self.no_answer_phrase = no_answer_phrase

    # ------------------------------------------------------------------
    def build_context_text(self, chunks: list) -> str:
        """Build numbered context string from retrieval results."""
        if not chunks:
            return ""
        parts = []
        for i, r in enumerate(chunks, 1):
            text = getattr(r, "text", str(r))
            parts.append(f"[{i}] {text}")
        return "\n\n".join(parts)

    def build(self, question: str, context_chunks: list) -> dict:
        """Return {"system": str, "user": str, "context_text": str}."""
        context_text = self.build_context_text(context_chunks)
        system = self.system_prompt.format(context=context_text or self.no_answer_phrase)
        user = self.user_template.format(question=question)
        return {"system": system, "user": user, "context_text": context_text}
