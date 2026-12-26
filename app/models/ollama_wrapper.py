"""Ollama LLM wrapper using LiteLLM for provider abstraction."""

import json
from collections.abc import Generator
from typing import Any

import requests
from litellm import completion, embedding

import config
from app.models.base import BaseLLM
from utils.logger import get_logger

logger = get_logger()

# Yielded once by generate(think=True) when the model starts reasoning. Not reply text:
# callers compare against it and must not show or store it.
THINKING_STARTED = "\x00thinking-started"


class OllamaWrapper(BaseLLM):
    """
    Ollama LLM wrapper using LiteLLM.

    LiteLLM provides a unified interface that makes it easy to switch
    between providers (Ollama, OpenAI, Anthropic) by changing model strings.
    """

    def __init__(
        self,
        model: str = config.LITELLM_CHAT_MODEL,
        embedding_model: str = config.LITELLM_EMBEDDING_MODEL,
        api_base: str = config.OLLAMA_BASE_URL,
        supports_thinking: bool = False,
    ):
        """
        Initialize Ollama wrapper.

        Args:
            model: LiteLLM model string (e.g., "ollama/gemma3:4b")
            embedding_model: LiteLLM embedding model string
            api_base: Ollama API base URL
            supports_thinking: True if the model accepts Ollama's `think` option
        """
        self.model = model
        self.embedding_model = embedding_model
        self.api_base = api_base
        self.supports_thinking = supports_thinking

    def generate(
        self,
        prompt: str,
        stream: bool = False,
        temperature: float = 0.7,
        think: bool | None = None,
    ) -> str | Generator[str]:
        """
        Generate response from prompt.

        Models with supports_thinking are called through Ollama's /api/chat, others
        through LiteLLM.

        Args:
            prompt: Input prompt text
            stream: If True, yield tokens as generated
            temperature: Sampling temperature
            think: Let the model reason before replying (streaming only, and only for
                models with supports_thinking). Off unless True.

        Returns:
            Complete response or token generator. With think=True the generator also
            yields THINKING_STARTED once, before the reply.
        """
        if stream and self.supports_thinking:
            return self._stream_chat(prompt, temperature, bool(think))

        try:
            if self.supports_thinking:
                return self._chat(prompt, temperature, config.CHAT_MAX_TOKENS)

            response = completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                stream=stream,
                temperature=temperature,
                api_base=self.api_base
            )

            if stream:
                return self._stream_tokens(response)
            return response.choices[0].message.content

        except Exception as e:  # model boundary: callers rely on "never raises"
            logger.warning("Generation error: %s", e, exc_info=True)
            if stream:
                return self._error_generator(str(e))
            return ""

    def _stream_tokens(self, response) -> Generator[str]:
        """Yield tokens from streaming response."""
        try:
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:  # model boundary: callers rely on "never raises"
            logger.warning("Streaming error: %s", e, exc_info=True)
            yield f"[Error: {e}]"

    def _chat_request(self, prompt: str, temperature: float, max_tokens: int,
                      think: bool, stream: bool) -> requests.Response:
        """
        POST to Ollama's /api/chat with thinking explicitly on or off.

        Calls Ollama directly rather than through LiteLLM so that `think` and `num_ctx`
        are sent as is. These models think by default, so off must be sent too.
        """
        response = requests.post(
            f"{self.api_base}/api/chat",
            json={
                "model": self.get_current_model(),
                "messages": [{"role": "user", "content": prompt}],
                "stream": stream,
                "think": think,
                "keep_alive": config.OLLAMA_KEEP_ALIVE,
                "options": {
                    "temperature": temperature,
                    "num_ctx": config.OLLAMA_NUM_CTX,
                    "num_predict": max_tokens,
                },
            },
            stream=stream,
            timeout=config.OLLAMA_CHAT_TIMEOUT,
        )
        if not response.ok:
            # Ollama explains failures in the body, e.g. "model not found"
            with response:
                raise RuntimeError(f"Ollama returned {response.status_code}: {response.text}")
        return response

    def _chat(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Get a complete answer from /api/chat with thinking off. Raises on failure."""
        with self._chat_request(prompt, temperature, max_tokens,
                                think=False, stream=False) as response:
            data = response.json()
        if data.get("done_reason") == "length":
            logger.warning("Answer stopped at the %d token limit", max_tokens)
        return data["message"]["content"]

    def _stream_chat(self, prompt: str, temperature: float, think: bool) -> Generator[str]:
        """
        Stream a reply from /api/chat.

        Reasoning arrives in `message.thinking`, separate from the reply in
        `message.content`, and is dropped here.
        """
        max_tokens = config.THINKING_MAX_TOKENS if think else config.CHAT_MAX_TOKENS
        thinking_started = False
        has_reply = False
        try:
            with self._chat_request(prompt, temperature, max_tokens,
                                    think=think, stream=True) as response:
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise RuntimeError(chunk["error"])

                    message = chunk.get("message") or {}
                    if think and message.get("thinking") and not thinking_started:
                        thinking_started = True
                        yield THINKING_STARTED
                    if message.get("content"):
                        has_reply = True
                        yield message["content"]

                    if chunk.get("done_reason") == "length":
                        logger.warning("Reply stopped at the %d token limit", max_tokens)
                        if not has_reply:
                            yield (f"[Error: the model used all {max_tokens} tokens before "
                                   "replying. Try again with Thinking off.]")
        except Exception as e:  # model boundary: callers rely on "never raises"
            logger.warning("Streaming error: %s", e, exc_info=True)
            # A stall mid-stream arrives as a ConnectionError, not a Timeout
            if isinstance(e, requests.exceptions.Timeout) or "timed out" in str(e).lower():
                yield (f"[Error: Ollama sent nothing for {config.OLLAMA_CHAT_TIMEOUT} seconds. "
                       "The model may be stuck loading, often because memory is low. "
                       "Close some apps and try again.]")
            else:
                yield f"[Error: {e}]"

    def _error_generator(self, error: str) -> Generator[str]:
        """Generate error message for streaming mode."""
        yield f"[Error: {error}]"

    def get_embedding(self, text: str) -> list[float] | None:
        """
        Get embedding vector using LiteLLM.

        Args:
            text: Text to embed

        Returns:
            Embedding vector or None on error
        """
        try:
            response = embedding(
                model=self.embedding_model,
                input=[text],
                api_base=self.api_base
            )
            return response.data[0]["embedding"]
        except Exception as e:  # model boundary: callers rely on "never raises"
            logger.warning("Embedding error: %s", e, exc_info=True)
            return None

    def generate_json(self, prompt: str, max_tokens: int | None = None) -> str | None:
        """
        Generate response expecting JSON output (non-streaming).

        Args:
            prompt: Prompt requesting JSON output
            max_tokens: Optional max tokens for response length

        Returns:
            Raw response string or None on error
        """
        try:
            if self.supports_thinking:
                return self._chat(prompt, config.JSON_GENERATION_TEMPERATURE,
                                  max_tokens or config.CHAT_MAX_TOKENS)

            kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": config.JSON_GENERATION_TEMPERATURE,
                "api_base": self.api_base
            }
            if max_tokens:
                kwargs["max_tokens"] = max_tokens
            response = completion(**kwargs)
            return response.choices[0].message.content
        except Exception as e:  # model boundary: callers rely on "never raises"
            logger.warning("JSON generation error: %s", e, exc_info=True)
            return None

    def list_available_models(self) -> list[dict[str, Any]]:
        """
        Query Ollama for downloaded models, filter out embedding models.

        Returns:
            List of model info dicts with name, size, etc.
        """
        try:
            response = requests.get(f"{self.api_base}/api/tags")
            response.raise_for_status()
            models = response.json().get('models', [])
            # Filter out embedding models
            return [m for m in models
                    if not any(p in m['name'].lower() for p in config.EMBEDDING_MODEL_PATTERNS)]
        except (requests.RequestException, KeyError) as e:
            logger.warning("Error listing models: %s", e)
            return []

    def unload_current_model(self) -> bool:
        """
        Unload current model from GPU using keep_alive: 0.

        Returns:
            True if successful, False otherwise
        """
        try:
            model_name = self.model.replace("ollama/", "")
            requests.post(
                f"{self.api_base}/api/generate",
                json={"model": model_name, "keep_alive": 0}
            )
            return True
        except requests.RequestException as e:
            logger.warning("Error unloading model: %s", e)
            return False

    def switch_model(self, model_name: str) -> bool:
        """
        Unload current model and switch to new one.

        Args:
            model_name: Name of the model to switch to (without ollama/ prefix)

        Returns:
            True if successful, False otherwise
        """
        self.unload_current_model()  # never raises: it catches its own errors
        self.model = f"ollama/{model_name}"
        self.supports_thinking = model_name.removesuffix(":latest") in config.THINKING_MODELS
        return True

    def get_current_model(self) -> str:
        """
        Return current model name without ollama/ prefix.

        Returns:
            Model name string
        """
        return self.model.replace("ollama/", "")
