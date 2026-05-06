"""Multi-query pre-retrieval processor — generates N alternative query formulations."""

import re

import httpx
from loguru import logger

from src.retrieval.pre_retrieval.base import BaseQueryProcessor

_PROMPT_TEMPLATE = (
    "Generate {n} different ways to ask the following question. "
    "Return each on a new line, numbered 1., 2., etc.\n"
    "Question: {query}"
)

_NUMBERED_LINE_RE = re.compile(r"^\s*\d+\.\s*(.+)$")


class MultiQueryProcessor(BaseQueryProcessor):
    """Generates N alternative formulations of the user query.

    Returns a list containing the original query plus all successfully
    parsed alternative formulations.  Falls back to ``[original_query]``
    if the LLM call fails or yields no parseable lines.
    """

    def __init__(
        self,
        llm_url: str,
        llm_model: str,
        n: int = 3,
        max_tokens: int = 400,
        timeout: float = 30.0,
    ) -> None:
        self.llm_url = llm_url.rstrip("/")
        self.llm_model = llm_model
        self.n = n
        self.max_tokens = max_tokens
        self.timeout = timeout

    # ------------------------------------------------------------------
    # BaseQueryProcessor interface
    # ------------------------------------------------------------------

    def process(self, query: str) -> list[str]:
        """Return the original query plus N alternative formulations."""
        prompt = _PROMPT_TEMPLATE.format(n=self.n, query=query)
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
            raw_text = data.get("response", "")
            alternatives = self._parse_numbered_list(raw_text)
            if alternatives:
                queries = [query] + alternatives
                logger.debug(
                    "MultiQuery: generated {} alternatives for query '{}'",
                    len(alternatives),
                    query,
                )
                return queries
            logger.warning("MultiQuery: could not parse alternatives, returning original query")
        except httpx.TimeoutException:
            logger.warning("MultiQuery: LLM request timed out, returning original query")
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "MultiQuery: HTTP error {}, returning original query",
                exc.response.status_code,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MultiQuery: unexpected error {}, returning original query", exc)
        return [query]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_numbered_list(text: str) -> list[str]:
        """Extract the text from numbered list lines (e.g. '1. some text')."""
        results: list[str] = []
        for line in text.splitlines():
            m = _NUMBERED_LINE_RE.match(line)
            if m:
                item = m.group(1).strip()
                if item:
                    results.append(item)
        return results
