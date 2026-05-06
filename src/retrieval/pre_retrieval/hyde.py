"""HyDE (Hypothetical Document Embeddings) pre-retrieval processor."""

import httpx
from loguru import logger

from src.retrieval.pre_retrieval.base import BaseQueryProcessor

_PROMPT_TEMPLATE = (
    "Generate a detailed answer to the following question as if you were an expert "
    "on HSE university regulations. Question: {query}\nAnswer:"
)


class HyDEProcessor(BaseQueryProcessor):
    """Generates a hypothetical answer document to use as the search query.

    Instead of embedding the raw user question, HyDE embeds a generated
    hypothetical answer.  This tends to produce vectors that are closer to
    real answer documents in the index.
    """

    def __init__(
        self,
        llm_url: str,
        llm_model: str,
        max_tokens: int = 500,
        timeout: float = 30.0,
    ) -> None:
        self.llm_url = llm_url.rstrip("/")
        self.llm_model = llm_model
        self.max_tokens = max_tokens
        self.timeout = timeout

    # ------------------------------------------------------------------
    # BaseQueryProcessor interface
    # ------------------------------------------------------------------

    def process(self, query: str) -> str:
        """Return a hypothetical answer document for the query.

        Falls back to the original query on any error so the pipeline
        can continue without crashing.
        """
        prompt = _PROMPT_TEMPLATE.format(query=query)
        try:
            response = httpx.post(
                f"{self.llm_url}/api/generate",
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": self.max_tokens},
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            generated = data.get("response", "").strip()
            if generated:
                logger.debug(
                    "HyDE generated hypothetical document ({} chars)", len(generated)
                )
                return generated
            logger.warning("HyDE: empty response from LLM, falling back to original query")
        except httpx.TimeoutException:
            logger.warning("HyDE: LLM request timed out, falling back to original query")
        except httpx.HTTPStatusError as exc:
            logger.warning("HyDE: LLM HTTP error {}, falling back", exc.response.status_code)
        except Exception as exc:  # noqa: BLE001
            logger.warning("HyDE: unexpected error {}, falling back", exc)
        return query
