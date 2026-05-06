"""Query reformulation pre-retrieval processor."""

import httpx
from loguru import logger

from src.retrieval.pre_retrieval.base import BaseQueryProcessor

_PROMPT_TEMPLATE = (
    "Rephrase the following question to improve search results in a university "
    "knowledge base. Return ONLY the rephrased question, nothing else.\n"
    "Original: {query}\nRephrased:"
)


class QueryReformulationProcessor(BaseQueryProcessor):
    """Rephrases the user query to improve retrieval recall.

    Calls an Ollama-compatible LLM to produce a single, semantically
    equivalent but syntactically improved version of the input query.
    Falls back to the original query on any LLM error.
    """

    def __init__(
        self,
        llm_url: str,
        llm_model: str,
        max_tokens: int = 200,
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
        """Return a rephrased version of the query."""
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
            rephrased = data.get("response", "").strip()
            if rephrased:
                logger.debug("QueryReformulation: '{}' -> '{}'", query, rephrased)
                return rephrased
            logger.warning(
                "QueryReformulation: empty response from LLM, keeping original query"
            )
        except httpx.TimeoutException:
            logger.warning(
                "QueryReformulation: LLM request timed out, keeping original query"
            )
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "QueryReformulation: HTTP error {}, keeping original query",
                exc.response.status_code,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("QueryReformulation: unexpected error {}, keeping original", exc)
        return query
