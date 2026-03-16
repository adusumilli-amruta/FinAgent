"""
Financial calculator tool for the agent.

Provides financial mathematics operations including compound growth,
DCF valuation, ratio analysis, and standard calculations.
"""

import math
from typing import Optional

from finagent.agent.tools.registry import ToolRegistry


def register_calculator(registry: ToolRegistry) -> None:
    """Register all calculator tools with the given registry."""

    @registry.register_tool(
        name="calculator",
        description=(
            "Perform financial calculations. Supports operations: "
            "'evaluate' (math expression), 'cagr' (compound annual growth rate), "
            "'dcf' (discounted cash flow), 'pe_ratio', 'debt_to_equity', "
            "'compound_interest', 'roi'."
        ),
    )
    def calculator(
        operation: str,
        expression: str = "",
        values: Optional[str] = None,
    ) -> str:
        """Execute a financial calculation."""
        try:
            if operation == "evaluate":
                # Safe math expression evaluation
                allowed = {
                    "__builtins__": {},
                    "abs": abs, "round": round, "min": min, "max": max,
                    "pow": pow, "sqrt": math.sqrt, "log": math.log,
                    "log10": math.log10, "exp": math.exp,
                }
                result = eval(expression, allowed)
                return f"Result: {result}"

            params = {}
            if values:
                for pair in values.split(","):
                    k, v = pair.strip().split("=")
                    params[k.strip()] = float(v.strip())

            if operation == "cagr":
                begin = params.get("begin_value", 100)
                end = params.get("end_value", 150)
                years = params.get("years", 5)
                cagr = (end / begin) ** (1 / years) - 1
                return f"CAGR: {cagr:.4%} ({begin} → {end} over {years} years)"

            elif operation == "dcf":
                cash_flows = [params.get(f"cf{i}", 0) for i in range(1, 11)]
                discount_rate = params.get("discount_rate", 0.10)
                terminal_growth = params.get("terminal_growth", 0.02)

                dcf_value = sum(
                    cf / (1 + discount_rate) ** i
                    for i, cf in enumerate(cash_flows, 1)
                    if cf != 0
                )
                # Terminal value
                if cash_flows[-1] != 0:
                    terminal = (
                        cash_flows[-1] * (1 + terminal_growth)
                        / (discount_rate - terminal_growth)
                    )
                    dcf_value += terminal / (1 + discount_rate) ** len(cash_flows)

                return f"DCF Value: ${dcf_value:,.2f} (discount rate: {discount_rate:.1%})"

            elif operation == "pe_ratio":
                price = params.get("price", 150)
                eps = params.get("eps", 6.5)
                pe = price / eps if eps != 0 else float("inf")
                return f"P/E Ratio: {pe:.2f}x (Price: ${price}, EPS: ${eps})"

            elif operation == "debt_to_equity":
                debt = params.get("total_debt", 50000)
                equity = params.get("total_equity", 100000)
                ratio = debt / equity if equity != 0 else float("inf")
                return f"Debt/Equity: {ratio:.2f}x (Debt: ${debt:,.0f}, Equity: ${equity:,.0f})"

            elif operation == "compound_interest":
                principal = params.get("principal", 10000)
                rate = params.get("rate", 0.05)
                years = params.get("years", 10)
                compounds = params.get("compounds_per_year", 12)
                final = principal * (1 + rate / compounds) ** (compounds * years)
                return f"Future Value: ${final:,.2f} (from ${principal:,.2f} at {rate:.1%} over {years:.0f} years)"

            elif operation == "roi":
                cost = params.get("cost", 1000)
                gain = params.get("gain", 1200)
                roi = (gain - cost) / cost
                return f"ROI: {roi:.2%} (Cost: ${cost:,.2f}, Gain: ${gain:,.2f})"

            else:
                return f"Unknown operation: {operation}. Available: evaluate, cagr, dcf, pe_ratio, debt_to_equity, compound_interest, roi"

        except Exception as e:
            return f"Calculation error: {str(e)}"
