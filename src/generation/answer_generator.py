"""AnswerGenerator — объединяет PromptBuilder + OllamaClient."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.generation.llm_client import OllamaClient
from src.generation.prompt_builder import PromptBuilder


@dataclass
class GeneratedAnswer:
    text: str
    sources: list[dict]          # [{source_id, title, url, chunk_id}]
    no_answer: bool
    latency_ms: int
    model: str
    retrieval_mode: str = "hybrid"
    context_text: str = ""


class AnswerGenerator:
    def __init__(self, llm: OllamaClient, prompt_builder: PromptBuilder):
        self.llm = llm
        self.prompt_builder = prompt_builder

    # ------------------------------------------------------------------
    async def generate(self, question: str, context_chunks: list) -> GeneratedAnswer:
        t0 = time.perf_counter()

        if not context_chunks:
            return GeneratedAnswer(
                text=self.prompt_builder.no_answer_phrase,
                sources=[],
                no_answer=True,
                latency_ms=0,
                model=self.llm.model,
                context_text="",
            )

        prompt = self.prompt_builder.build(question, context_chunks)
        answer_text = await self.llm.generate(prompt["system"], prompt["user"])

        no_answer = self.prompt_builder.no_answer_phrase.lower() in answer_text.lower()
        sources = self._extract_sources(context_chunks)

        return GeneratedAnswer(
            text=answer_text,
            sources=sources,
            no_answer=no_answer,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            model=self.llm.model,
            context_text=prompt.get("context_text", ""),
        )

    def generate_sync(self, question: str, context_chunks: list) -> GeneratedAnswer:
        """Sync wrapper for notebooks/CLI."""
        import asyncio
        return asyncio.run(self.generate(question, context_chunks))

    # ------------------------------------------------------------------
    def _extract_sources(self, chunks: list) -> list[dict]:
        seen: set = set()
        sources: list[dict] = []
        for r in chunks:
            metadata = getattr(r, "metadata", {}) or {}
            sid = metadata.get("source_id") or getattr(r, "source_id", None) or ""
            if sid not in seen:
                seen.add(sid)
                sources.append({
                    "source_id": sid,
                    "title": metadata.get("title", ""),
                    "url": metadata.get("url", ""),
                    "chunk_id": getattr(r, "chunk_id", ""),
                })
        return sources
