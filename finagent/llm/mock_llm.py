"""
Mock LLM for demonstration and testing.

Provides realistic financial reasoning responses without requiring
API keys or external services. Supports both standard generation
and tool-calling simulation.
"""

import json
import random
from typing import Optional

from finagent.llm.base import BaseLLM, LLMResponse


# ---------------------------------------------------------------------------
# Pre-defined financial reasoning responses for demo mode
# ---------------------------------------------------------------------------
_FINANCIAL_RESPONSES = {
    "market_analysis": [
        "Based on the retrieved financial documents, the current market conditions "
        "show a mixed outlook. Key indicators suggest:\n\n"
        "1. **GDP Growth**: Q3 2024 GDP growth came in at 2.8%, slightly above "
        "consensus estimates of 2.5%.\n"
        "2. **Inflation**: Core PCE remains at 2.7%, above the Fed's 2% target "
        "but trending downward.\n"
        "3. **Employment**: Non-farm payrolls added 254K jobs, indicating continued "
        "labor market strength.\n\n"
        "**Conclusion**: The economy shows resilience with moderating inflation, "
        "suggesting a potential soft landing scenario.",
    ],
    "company_analysis": [
        "Analyzing the company's financial statements reveals:\n\n"
        "- **Revenue Growth**: 15.2% YoY, driven primarily by cloud services segment\n"
        "- **Gross Margin**: Expanded 230bps to 62.4%, reflecting operational leverage\n"
        "- **Free Cash Flow**: $8.2B, representing a 28% FCF margin\n"
        "- **Debt/EBITDA**: 1.4x, well within investment-grade parameters\n\n"
        "The company maintains strong competitive positioning with a growing moat "
        "in enterprise software. DCF analysis suggests a fair value range of $185-$210 "
        "per share, representing 12-18% upside from current levels.",
    ],
    "risk_assessment": [
        "Risk assessment for the portfolio reveals several key factors:\n\n"
        "1. **Concentration Risk**: Top 5 holdings represent 42% of portfolio value\n"
        "2. **Sector Exposure**: Overweight technology (38% vs. 28% benchmark)\n"
        "3. **Geographic Risk**: 85% US exposure, limited emerging market diversification\n"
        "4. **Duration Risk**: Average bond duration of 6.2 years, sensitive to rate changes\n\n"
        "**Recommendation**: Consider rebalancing into defensive sectors and adding "
        "international exposure to reduce concentration risk.",
    ],
}

_REACT_TEMPLATES = {
    "search": (
        'Thought: I need to find relevant financial information to answer this question.\n'
        'Action: document_search\n'
        'Action Input: {{"query": "{query}"}}'
    ),
    "calculate": (
        'Thought: I need to perform a financial calculation to provide an accurate answer.\n'
        'Action: calculator\n'
        'Action Input: {{"expression": "{expression}", "operation": "{operation}"}}'
    ),
    "lookup": (
        'Thought: I should look up the latest financial data for this analysis.\n'
        'Action: data_lookup\n'
        'Action Input: {{"ticker": "{ticker}", "metric": "{metric}"}}'
    ),
    "summarize": (
        'Thought: I have gathered enough information. Let me summarize the findings.\n'
        'Action: summarizer\n'
        'Action Input: {{"text": "{text}", "max_length": 200}}'
    ),
    "final_answer": (
        'Thought: I now have enough information to provide a comprehensive answer.\n'
        'Final Answer: {answer}'
    ),
}


class MockFinancialLLM(BaseLLM):
    """
    Mock LLM that produces realistic financial reasoning responses.

    This backend enables full system demonstration without API keys.
    It simulates ReAct-style reasoning with tool calls and produces
    domain-specific financial analysis.

    Args:
        model_name: Identifier for the mock model.
        temperature: Controls response randomness (used for seed selection).
        max_tokens: Maximum response length.
        reasoning_steps: Number of ReAct steps to simulate per query.
    """

    def __init__(
        self,
        model_name: str = "finagent-mock-v1",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        reasoning_steps: int = 3,
        **kwargs,
    ):
        super().__init__(model_name, temperature, max_tokens, **kwargs)
        self.reasoning_steps = reasoning_steps
        self._step_counter = 0

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> LLMResponse:
        """Generate a mock financial response based on prompt keywords."""
        self._call_count += 1
        prompt_lower = prompt.lower()

        # Select response category based on prompt content
        if any(kw in prompt_lower for kw in ["market", "economy", "gdp", "inflation"]):
            category = "market_analysis"
        elif any(kw in prompt_lower for kw in ["company", "stock", "revenue", "earnings"]):
            category = "company_analysis"
        elif any(kw in prompt_lower for kw in ["risk", "portfolio", "hedge", "exposure"]):
            category = "risk_assessment"
        else:
            category = random.choice(list(_FINANCIAL_RESPONSES.keys()))

        response_text = random.choice(_FINANCIAL_RESPONSES[category])

        return LLMResponse(
            text=response_text,
            model=self.model_name,
            usage={
                "prompt_tokens": self.count_tokens(prompt),
                "completion_tokens": self.count_tokens(response_text),
                "total_tokens": self.count_tokens(prompt) + self.count_tokens(response_text),
            },
        )

    def generate_with_tools(
        self,
        prompt: str,
        tools: list[dict],
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate a ReAct-style response with simulated tool calls.

        Cycles through search → calculate → lookup → final_answer
        to demonstrate multi-step reasoning.
        """
        self._call_count += 1
        self._step_counter += 1
        prompt_lower = prompt.lower()

        # Determine current step in the reasoning chain
        step = self._step_counter % (self.reasoning_steps + 1)

        if step == 1:
            query = self._extract_query(prompt)
            text = _REACT_TEMPLATES["search"].format(query=query)
        elif step == 2:
            text = _REACT_TEMPLATES["calculate"].format(
                expression="revenue_growth * margin_expansion",
                operation="compound_growth",
            )
        elif step == 3:
            ticker = self._extract_ticker(prompt)
            text = _REACT_TEMPLATES["lookup"].format(
                ticker=ticker, metric="pe_ratio"
            )
        else:
            self._step_counter = 0
            # Select a final answer based on domain
            if any(kw in prompt_lower for kw in ["market", "economy"]):
                answer = _FINANCIAL_RESPONSES["market_analysis"][0]
            elif any(kw in prompt_lower for kw in ["risk", "portfolio"]):
                answer = _FINANCIAL_RESPONSES["risk_assessment"][0]
            else:
                answer = _FINANCIAL_RESPONSES["company_analysis"][0]
            text = _REACT_TEMPLATES["final_answer"].format(answer=answer)

        return LLMResponse(
            text=text,
            model=self.model_name,
            usage={
                "prompt_tokens": self.count_tokens(prompt),
                "completion_tokens": self.count_tokens(text),
                "total_tokens": self.count_tokens(prompt) + self.count_tokens(text),
            },
        )

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _extract_query(prompt: str) -> str:
        """Extract a search query from the prompt."""
        keywords = ["revenue", "growth", "market", "risk", "earnings"]
        found = [kw for kw in keywords if kw in prompt.lower()]
        return " ".join(found) if found else "financial analysis"

    @staticmethod
    def _extract_ticker(prompt: str) -> str:
        """Extract a stock ticker from the prompt."""
        common_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
        prompt_upper = prompt.upper()
        for ticker in common_tickers:
            if ticker in prompt_upper:
                return ticker
        return "AAPL"
