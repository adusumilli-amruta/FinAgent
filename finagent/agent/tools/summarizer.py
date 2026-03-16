"""
Text summarization tool for the agent.

Provides multi-document summarization with key insight extraction,
optimized for financial text.
"""

from typing import Optional

from finagent.agent.tools.registry import ToolRegistry
from finagent.llm.base import BaseLLM


def register_summarizer(registry: ToolRegistry, llm: Optional[BaseLLM] = None) -> None:
    """Register the summarization tool."""

    @registry.register_tool(
        name="summarizer",
        description=(
            "Summarize financial text, extracting key insights, metrics, "
            "and conclusions. Can summarize a single document or synthesize "
            "multiple sources. Returns a concise summary with bullet points."
        ),
    )
    def summarizer(text: str, max_length: int = 200, focus: str = "") -> str:
        """Summarize text with key financial insights."""
        if not text.strip():
            return "No text provided to summarize."

        if llm is not None:
            focus_clause = f" Focus on: {focus}." if focus else ""
            prompt = (
                f"Summarize the following financial text in {max_length} words or fewer. "
                f"Extract key metrics, figures, and conclusions.{focus_clause}\n\n"
                f"Text:\n{text}\n\nSummary:"
            )
            response = llm.generate(prompt=prompt, max_tokens=max_length * 2)
            return response.text

        # Fallback: extractive summarization
        return _extractive_summarize(text, max_length)


def _extractive_summarize(text: str, max_length: int) -> str:
    """
    Simple extractive summarization for demo/fallback mode.

    Scores sentences by keyword density and selects top ones.
    """
    import re

    # Financial keyword scoring
    keywords = {
        "revenue", "growth", "profit", "margin", "increase", "decrease",
        "billion", "million", "percent", "%", "quarter", "year",
        "earnings", "ratio", "risk", "return", "valuation", "market",
        "dividend", "cash flow", "debt", "equity", "forecast",
    }

    sentences = re.split(r'(?<=[.!?])\s+', text)
    if not sentences:
        return text[:max_length * 4]

    scored = []
    for sent in sentences:
        words = sent.lower().split()
        score = sum(1 for w in words if w.strip(".,;:") in keywords)
        # Bonus for sentences with numbers
        score += len(re.findall(r'\d+\.?\d*%?', sent)) * 0.5
        # Bonus for shorter, punchier sentences
        if len(words) < 30:
            score *= 1.2
        scored.append((score, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    summary_parts = []
    total_words = 0
    for _, sent in scored:
        word_count = len(sent.split())
        if total_words + word_count > max_length:
            break
        summary_parts.append(sent)
        total_words += word_count

    if not summary_parts:
        summary_parts = [scored[0][1]] if scored else [text[:max_length * 4]]

    return " ".join(summary_parts)
