"""
FinAgent: Financial AI Research Agent
=====================================

A modular, research-grade financial reasoning system combining
retrieval-augmented generation with multi-tool AI agents.

Key Components:
    - rag: Retrieval-Augmented Generation pipeline
    - agent: ReAct-style AI agent with tool calling
    - evaluation: Financial QA benchmarking suite
    - llm: Pluggable LLM interface layer
"""

__version__ = "0.1.0"
__author__ = "Amruta Adusumilli"

from finagent.llm.base import BaseLLM
from finagent.llm.mock_llm import MockFinancialLLM

__all__ = ["BaseLLM", "MockFinancialLLM", "__version__"]
