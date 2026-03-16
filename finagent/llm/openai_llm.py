"""
OpenAI LLM backend.

Provides integration with OpenAI's API for production use.
Supports both standard generation and tool-calling (function calling).
"""

import os
import json
from typing import Optional

from finagent.llm.base import BaseLLM, LLMResponse

try:
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


class OpenAILLM(BaseLLM):
    """
    OpenAI API-backed LLM interface.

    Connects to OpenAI GPT models for production-quality generation
    and tool calling. Requires OPENAI_API_KEY environment variable.

    Args:
        model_name: OpenAI model identifier (e.g., 'gpt-4', 'gpt-4-turbo').
        temperature: Sampling temperature for generation.
        max_tokens: Maximum tokens to generate.
        api_key: OpenAI API key. Falls back to OPENAI_API_KEY env var.
    """

    def __init__(
        self,
        model_name: str = "gpt-4",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(model_name, temperature, max_tokens, **kwargs)

        if not _OPENAI_AVAILABLE:
            raise ImportError(
                "openai package is not installed. "
                "Run: pip install openai"
            )

        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment "
                "variable or pass api_key parameter."
            )

        self.client = OpenAI(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate text using OpenAI's chat completions API."""
        self._call_count += 1
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            stop=stop_sequences,
        )

        choice = response.choices[0]
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

        return LLMResponse(
            text=choice.message.content or "",
            model=response.model,
            usage=usage,
            raw_response=response,
        )

    def generate_with_tools(
        self,
        prompt: str,
        tools: list[dict],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate with OpenAI function calling.

        Converts tool schemas to OpenAI function format and
        returns structured tool-call responses.
        """
        self._call_count += 1
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Convert tool schemas to OpenAI function-calling format
        openai_tools = []
        for t in tools:
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {}),
                },
            })

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=openai_tools if openai_tools else None,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        choice = response.choices[0]

        # Format tool calls as ReAct-style text for agent parsing
        if choice.message.tool_calls:
            tool_call = choice.message.tool_calls[0]
            text = (
                f"Action: {tool_call.function.name}\n"
                f"Action Input: {tool_call.function.arguments}"
            )
        else:
            text = choice.message.content or ""

        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

        return LLMResponse(
            text=text,
            model=response.model,
            usage=usage,
            raw_response=response,
        )
