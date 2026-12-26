"""Web search service: Ollama web search (default) or Tavily.

Ephemeral search — results are used for one response then discarded.
Never stores results in memory or vector store.
"""

import time

import requests

import config
from utils.logger import get_logger

logger = get_logger(__name__)

PROVIDERS = {"ollama": "Ollama", "tavily": "Tavily"}   # WEB_SEARCH_PROVIDER value -> name
TAVILY_API_URL = "https://api.tavily.com/search"


class WebSearchService:
    """Handles web search via the Ollama web search API or Tavily."""

    def __init__(self):
        self.provider = config.WEB_SEARCH_PROVIDER
        self.enabled = config.WEB_SEARCH_ENABLED
        self.max_results = config.WEB_SEARCH_MAX_RESULTS
        self.max_chars_per_result = config.WEB_SEARCH_MAX_CHARS_PER_RESULT
        self.max_total_chars = config.WEB_SEARCH_MAX_TOTAL_CHARS
        self.timeout = config.WEB_SEARCH_TIMEOUT
        self.search_depth = config.WEB_SEARCH_DEPTH

        if self.provider == "ollama":
            self.api_key = config.OLLAMA_API_KEY
            self.api_url = config.OLLAMA_WEB_SEARCH_URL
        elif self.provider == "tavily":
            self.api_key = config.TAVILY_API_KEY
            self.api_url = TAVILY_API_URL
        else:
            self.api_key = ""
            self.api_url = ""

        if self.unavailable_reason:
            logger.warning(f"Web search will be unavailable: {self.unavailable_reason}")

    @property
    def unavailable_reason(self) -> str | None:
        """Why web search can't run, in words the user can act on (None if it can)."""
        if not self.enabled:
            return "Web search is turned off (WEB_SEARCH_ENABLED in config.py)."
        if self.provider not in PROVIDERS:
            return (f"Unknown WEB_SEARCH_PROVIDER '{self.provider}' "
                    f"(use {' or '.join(PROVIDERS)}).")
        if not self.api_key:
            return f"{self.provider.upper()}_API_KEY is not set in .env."
        return None

    @property
    def is_available(self) -> bool:
        """Check if web search is configured and enabled."""
        return self.unavailable_reason is None

    def search(self, query: str) -> dict:
        """Execute a web search and return formatted results.

        Args:
            query: Search query string.

        Returns:
            dict with keys: results, query, result_count, error
        """
        if self.unavailable_reason:
            return self._error_result(query, self.unavailable_reason)

        start = time.perf_counter()
        try:
            raw_results = self._request(query)
            results = self._truncate_results(raw_results)

            elapsed = (time.perf_counter() - start) * 1000
            logger.info(
                f"[WEB_SEARCH] provider={self.provider} query=\"{query}\" "
                f"results={len(results)} time={elapsed:.1f}ms"
            )

            return {
                "results": results,
                "query": query,
                "result_count": len(results),
                "error": None,
            }

        except requests.exceptions.Timeout:
            elapsed = (time.perf_counter() - start) * 1000
            logger.warning(
                f"[WEB_SEARCH] Timeout after {elapsed:.1f}ms for query=\"{query}\""
            )
            return self._error_result(query, f"Search timed out after {self.timeout}s")
        except (requests.exceptions.RequestException, ValueError) as e:
            # ValueError covers a response body that isn't valid JSON
            elapsed = (time.perf_counter() - start) * 1000
            logger.warning(
                f"[WEB_SEARCH] Request error after {elapsed:.1f}ms: {e}"
            )
            return self._error_result(query, self._explain(e))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _explain(self, error: Exception) -> str:
        """Turn a request error into a message the user can act on."""
        name = PROVIDERS[self.provider]
        if isinstance(error, requests.exceptions.ConnectionError):
            return f"Couldn't connect to {name}."
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403):
            return f"{name} rejected the API key."
        if status == 402:
            return f"{name} needs usage credits or a paid plan for web search."
        if status in (429, 432, 433):   # 432 and 433 are Tavily's plan and spending limits
            return f"{name}'s usage limit has been reached."
        return str(error)

    def _request(self, query: str) -> list[dict]:
        """Call the configured provider and return its raw result list.

        Both providers return ``{"results": [{"title", "url", "content"}, ...]}``.
        Raises requests exceptions (or ValueError on bad JSON); search() catches them.
        """
        payload = {"query": query, "max_results": self.max_results}
        if self.provider == "tavily":
            payload["search_depth"] = self.search_depth
        resp = requests.post(
            self.api_url,
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return (resp.json() or {}).get("results") or []

    def _truncate_results(self, raw_results: list[dict]) -> list[dict]:
        """Map raw results to title/url/content and apply the per-result and total caps."""
        results = []
        total_chars = 0

        for item in raw_results:
            content = (item.get("content") or "")[:self.max_chars_per_result]
            if total_chars + len(content) > self.max_total_chars:
                content = content[:self.max_total_chars - total_chars]
            total_chars += len(content)

            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": content,
            })

            if total_chars >= self.max_total_chars:
                break

        return results

    @staticmethod
    def _error_result(query: str, error: str) -> dict:
        return {"results": [], "query": query, "result_count": 0, "error": error}

    def format_for_prompt(self, search_results: dict) -> str:
        """Format search results as a text block for injection into the LLM prompt.

        Returns empty string if there are no results or an error occurred.
        """
        if search_results.get("error") or not search_results.get("results"):
            return ""

        lines = ["[Web Search Results]"]
        for result in search_results["results"]:
            title = result.get("title", "Untitled")
            url = result.get("url", "")
            content = result.get("content", "")
            lines.append(f"Source: {title} ({url})")
            lines.append(content)
            lines.append("")

        return "\n".join(lines).rstrip()

    def format_sources_for_response(self, search_results: dict) -> str:
        """Format source URLs for appending to the assistant response.

        Returns empty string if there are no results or an error occurred.
        """
        if search_results.get("error") or not search_results.get("results"):
            return ""

        lines = ["\n\n**Sources:**"]
        for result in search_results["results"]:
            title = result.get("title", "Untitled")
            url = result.get("url", "")
            if url:
                lines.append(f"- [{title}]({url})")

        return "\n".join(lines) if len(lines) > 1 else ""
