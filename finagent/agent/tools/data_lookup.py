"""
Financial data lookup tool.

Provides simulated financial data retrieval for company fundamentals,
market data, and economic indicators. In production, this would
connect to financial data APIs (Bloomberg, Yahoo Finance, etc.).
"""

from finagent.agent.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Simulated financial database
# ---------------------------------------------------------------------------
_COMPANY_DATA = {
    "AAPL": {
        "name": "Apple Inc.",
        "sector": "Technology",
        "market_cap": "2.87T",
        "pe_ratio": 28.5,
        "eps": 6.42,
        "revenue": "394.3B",
        "revenue_growth": "2.1%",
        "profit_margin": "25.3%",
        "dividend_yield": "0.55%",
        "beta": 1.24,
        "52w_high": 199.62,
        "52w_low": 164.08,
        "price": 189.84,
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "sector": "Technology",
        "market_cap": "3.12T",
        "pe_ratio": 35.2,
        "eps": 11.86,
        "revenue": "227.6B",
        "revenue_growth": "15.2%",
        "profit_margin": "35.4%",
        "dividend_yield": "0.72%",
        "beta": 0.89,
        "52w_high": 430.82,
        "52w_low": 309.45,
        "price": 417.53,
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "sector": "Technology",
        "market_cap": "2.18T",
        "pe_ratio": 25.8,
        "eps": 6.85,
        "revenue": "339.9B",
        "revenue_growth": "12.8%",
        "profit_margin": "24.0%",
        "dividend_yield": "0.45%",
        "beta": 1.06,
        "52w_high": 191.75,
        "52w_low": 130.67,
        "price": 176.82,
    },
    "AMZN": {
        "name": "Amazon.com Inc.",
        "sector": "Consumer Discretionary",
        "market_cap": "1.95T",
        "pe_ratio": 58.3,
        "eps": 3.24,
        "revenue": "620.1B",
        "revenue_growth": "11.8%",
        "profit_margin": "7.3%",
        "dividend_yield": "0.00%",
        "beta": 1.15,
        "52w_high": 201.20,
        "52w_low": 144.05,
        "price": 188.99,
    },
    "NVDA": {
        "name": "NVIDIA Corporation",
        "sector": "Technology",
        "market_cap": "3.39T",
        "pe_ratio": 62.4,
        "eps": 2.19,
        "revenue": "96.3B",
        "revenue_growth": "122.4%",
        "profit_margin": "55.0%",
        "dividend_yield": "0.02%",
        "beta": 1.68,
        "52w_high": 152.89,
        "52w_low": 47.32,
        "price": 136.74,
    },
}

_ECONOMIC_DATA = {
    "gdp_growth": {"value": "2.8%", "period": "Q3 2024", "trend": "stable"},
    "inflation": {"value": "2.7%", "period": "Nov 2024", "trend": "declining"},
    "unemployment": {"value": "3.7%", "period": "Dec 2024", "trend": "stable"},
    "fed_rate": {"value": "4.50-4.75%", "period": "Dec 2024", "trend": "declining"},
    "10y_treasury": {"value": "4.28%", "period": "Dec 2024", "trend": "stable"},
    "sp500_pe": {"value": "22.4x", "period": "Dec 2024", "trend": "above_average"},
    "vix": {"value": "14.2", "period": "Dec 2024", "trend": "low"},
}


def register_data_lookup(registry: ToolRegistry) -> None:
    """Register the financial data lookup tool."""

    @registry.register_tool(
        name="data_lookup",
        description=(
            "Look up financial data for companies or economic indicators. "
            "For companies, use 'ticker' parameter with stock symbol (e.g., AAPL, MSFT). "
            "For economic data, use 'metric' parameter (e.g., gdp_growth, inflation, "
            "fed_rate, unemployment, 10y_treasury, sp500_pe, vix). "
            "Optionally specify a specific 'field' for company data."
        ),
    )
    def data_lookup(
        ticker: str = "",
        metric: str = "",
        field: str = "",
    ) -> str:
        """Look up financial data."""
        if ticker:
            return _lookup_company(ticker.upper(), field)
        elif metric:
            return _lookup_economic(metric.lower())
        else:
            return "Please specify either 'ticker' (e.g., AAPL) or 'metric' (e.g., gdp_growth)."


def _lookup_company(ticker: str, field: str = "") -> str:
    """Look up company financial data."""
    if ticker not in _COMPANY_DATA:
        available = ", ".join(_COMPANY_DATA.keys())
        return f"Data not available for {ticker}. Available: {available}"

    data = _COMPANY_DATA[ticker]

    if field:
        if field in data:
            return f"{ticker} {field}: {data[field]}"
        else:
            return f"Field '{field}' not found. Available: {', '.join(data.keys())}"

    lines = [f"Financial Data for {data['name']} ({ticker}):"]
    lines.append(f"  Sector: {data['sector']}")
    lines.append(f"  Market Cap: ${data['market_cap']}")
    lines.append(f"  Price: ${data['price']}")
    lines.append(f"  P/E Ratio: {data['pe_ratio']}x")
    lines.append(f"  EPS: ${data['eps']}")
    lines.append(f"  Revenue: ${data['revenue']}")
    lines.append(f"  Revenue Growth: {data['revenue_growth']}")
    lines.append(f"  Profit Margin: {data['profit_margin']}")
    lines.append(f"  Dividend Yield: {data['dividend_yield']}")
    lines.append(f"  Beta: {data['beta']}")
    lines.append(f"  52W Range: ${data['52w_low']} - ${data['52w_high']}")
    return "\n".join(lines)


def _lookup_economic(metric: str) -> str:
    """Look up economic indicator data."""
    if metric not in _ECONOMIC_DATA:
        available = ", ".join(_ECONOMIC_DATA.keys())
        return f"Metric '{metric}' not found. Available: {available}"

    data = _ECONOMIC_DATA[metric]
    return (
        f"{metric.replace('_', ' ').title()}: {data['value']} "
        f"(as of {data['period']}, trend: {data['trend']})"
    )
