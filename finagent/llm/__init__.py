"""LLM interface layer with pluggable backends."""

from finagent.llm.base import BaseLLM
from finagent.llm.mock_llm import MockFinancialLLM

__all__ = ["BaseLLM", "MockFinancialLLM"]
