"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod
from collections.abc import Generator


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.

    Provides a unified interface for chat generation and embeddings,
    enabling easy switching between different LLM backends (Ollama, OpenAI, etc.).
    """

    # True if generate() accepts think=True/False (see OllamaWrapper)
    supports_thinking: bool = False

    @abstractmethod
    def generate(
        self,
        prompt: str,
        stream: bool = False,
        temperature: float = 0.7
    ) -> str | Generator[str]:
        """
        Generate response from prompt.

        Args:
            prompt: The input prompt text
            stream: If True, yield tokens as they're generated
            temperature: Sampling temperature (0.0-1.0)

        Returns:
            If stream=False: Complete response string
            If stream=True: Generator yielding tokens
        """

    @abstractmethod
    def get_embedding(self, text: str) -> list[float] | None:
        """
        Get embedding vector for text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats, or None on error
        """

    @abstractmethod
    def generate_json(self, prompt: str, max_tokens: int | None = None) -> str | None:
        """
        Generate response expecting JSON output.

        Args:
            prompt: Prompt requesting JSON output
            max_tokens: Optional max tokens for response length

        Returns:
            Raw response string (caller should parse JSON), or None on error
        """
