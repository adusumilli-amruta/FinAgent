"""
Abstract base class for LLM backends.

Provides a unified interface for text generation that can be backed by
different providers (OpenAI, HuggingFace, or mock for testing).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    raw_response: Optional[Any] = None

    @property
    def total_tokens(self) -> int:
        return self.usage.get("total_tokens", 0)


class BaseLLM(ABC):
    """
    Abstract base class for Language Model interfaces.

    All LLM backends must implement the `generate` method. This provides
    a consistent API across providers (OpenAI, HuggingFace, mock).

    Example:
        >>> llm = MockFinancialLLM()
        >>> response = llm.generate("What is the P/E ratio of AAPL?")
        >>> print(response.text)
    """

    def __init__(
        self,
        model_name: str = "default",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        **kwargs,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._call_count = 0

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> LLMResponse:
        """
        Generate text from a prompt.

        Args:
            prompt: The user/input prompt.
            system_prompt: Optional system-level instruction.
            temperature: Override default temperature for this call.
            max_tokens: Override default max tokens for this call.
            stop_sequences: Sequences that trigger generation stop.

        Returns:
            LLMResponse with generated text and metadata.
        """
        ...

    @abstractmethod
    def generate_with_tools(
        self,
        prompt: str,
        tools: list[dict],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate text with tool-calling capabilities.

        Args:
            prompt: The user/input prompt.
            tools: List of tool schemas the LLM can invoke.
            system_prompt: Optional system instruction.

        Returns:
            LLMResponse that may include tool call directives.
        """
        ...

    def count_tokens(self, text: str) -> int:
        """Approximate token count (4 chars ≈ 1 token)."""
        return len(text) // 4

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name})"
