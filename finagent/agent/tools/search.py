"""
Document search tool powered by the RAG pipeline.

Enables the agent to search through indexed financial documents
using the hybrid retrieval system.
"""

from typing import Optional

from finagent.agent.tools.registry import ToolRegistry
from finagent.rag.retriever import HybridRetriever


def register_search(registry: ToolRegistry, retriever: Optional[HybridRetriever] = None) -> None:
    """Register the document search tool with the given registry."""

    @registry.register_tool(
        name="document_search",
        description=(
            "Search through indexed financial documents to find relevant "
            "information. Returns the most relevant passages with relevance "
            "scores. Use this to find specific data points, trends, or "
            "analysis from financial reports and documents."
        ),
    )
    def document_search(query: str, top_k: int = 5) -> str:
        """Search financial documents for relevant information."""
        if retriever is None or not retriever.chunks:
            # Demo fallback with realistic mock results
            return _mock_search(query)

        results = retriever.retrieve(query, top_k=top_k)

        if not results:
            return f"No relevant documents found for query: '{query}'"

        output_parts = [f"Found {len(results)} relevant passages:\n"]
        for i, result in enumerate(results, 1):
            output_parts.append(
                f"[Result {i}] (Score: {result.score:.3f}, "
                f"Doc: {result.chunk.doc_id})\n"
                f"{result.chunk.text[:300]}..."
                if len(result.chunk.text) > 300
                else f"[Result {i}] (Score: {result.score:.3f}, "
                f"Doc: {result.chunk.doc_id})\n"
                f"{result.chunk.text}"
            )

        return "\n\n".join(output_parts)


def _mock_search(query: str) -> str:
    """Provide realistic mock search results for demo mode."""
    query_lower = query.lower()

    if any(kw in query_lower for kw in ["revenue", "earnings", "income"]):
        return (
            "Found 3 relevant passages:\n\n"
            "[Result 1] (Score: 0.892, Doc: 10K_2024)\n"
            "Total revenue for FY2024 reached $94.8 billion, representing a 15.2% "
            "increase year-over-year. Cloud services revenue grew 28% to $38.2 billion, "
            "accounting for 40.3% of total revenue.\n\n"
            "[Result 2] (Score: 0.847, Doc: earnings_call_Q4)\n"
            "Operating income expanded to $28.4 billion with margins improving 230 basis "
            "points to 30.0%. This expansion was driven by higher-margin cloud services "
            "mix and operational efficiencies.\n\n"
            "[Result 3] (Score: 0.791, Doc: analyst_report)\n"
            "Consensus EPS estimates for FY2025 stand at $12.40, implying 18% growth. "
            "The company has beaten estimates for 8 consecutive quarters."
        )
    elif any(kw in query_lower for kw in ["risk", "volatility", "exposure"]):
        return (
            "Found 3 relevant passages:\n\n"
            "[Result 1] (Score: 0.876, Doc: risk_report_2024)\n"
            "Market risk exposure increased 12% QoQ due to higher equity allocation. "
            "VaR at 95% confidence: $142M daily. Stress test scenarios indicate maximum "
            "drawdown of 18.5% under severe recession.\n\n"
            "[Result 2] (Score: 0.823, Doc: portfolio_analysis)\n"
            "Sector concentration risk remains elevated with technology comprising 38.2% "
            "of portfolio value versus 28.1% benchmark weight. Recommended rebalancing "
            "toward defensive sectors.\n\n"
            "[Result 3] (Score: 0.788, Doc: macro_outlook)\n"
            "Key risks for 2025: persistent inflation (probability: 25%), geopolitical "
            "escalation (probability: 15%), credit cycle deterioration (probability: 20%)."
        )
    else:
        return (
            "Found 2 relevant passages:\n\n"
            "[Result 1] (Score: 0.834, Doc: market_overview)\n"
            "The S&P 500 advanced 24.2% in 2024, driven by AI-related earnings growth "
            "and accommodative monetary policy. The technology sector led gains with 35.7% "
            "return, while utilities and healthcare underperformed.\n\n"
            "[Result 2] (Score: 0.756, Doc: economic_indicators)\n"
            "Leading economic indicators suggest continued but moderating growth in 2025. "
            "PMI at 52.1, consumer confidence index at 102.6, and unemployment at 3.7%."
        )
