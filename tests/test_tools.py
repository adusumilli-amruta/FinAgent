"""Tests for agent tools."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.agent.tools.registry import ToolRegistry
from finagent.agent.tools.calculator import register_calculator
from finagent.agent.tools.data_lookup import register_data_lookup
from finagent.agent.tools.summarizer import register_summarizer
from finagent.agent.tools.search import register_search


def test_tool_registry():
    """Test tool registration and invocation."""
    registry = ToolRegistry()

    @registry.register_tool(description="Add two numbers")
    def add(a: float, b: float) -> float:
        return a + b

    assert "add" in registry
    assert len(registry) == 1
    result = registry.invoke("add", {"a": 1.0, "b": 2.0})
    assert result == 3.0


def test_calculator_cagr():
    """Test CAGR calculation."""
    registry = ToolRegistry()
    register_calculator(registry)

    result = registry.invoke("calculator", {
        "operation": "cagr",
        "values": "begin_value=100,end_value=150,years=5",
    })
    assert "CAGR" in result
    assert "%" in result


def test_calculator_pe():
    """Test P/E ratio calculation."""
    registry = ToolRegistry()
    register_calculator(registry)

    result = registry.invoke("calculator", {
        "operation": "pe_ratio",
        "values": "price=150,eps=6.25",
    })
    assert "P/E" in result
    assert "24.00" in result


def test_calculator_evaluate():
    """Test expression evaluation."""
    registry = ToolRegistry()
    register_calculator(registry)

    result = registry.invoke("calculator", {
        "operation": "evaluate",
        "expression": "100 * 1.15 ** 5",
    })
    assert "Result" in result


def test_data_lookup_company():
    """Test company data lookup."""
    registry = ToolRegistry()
    register_data_lookup(registry)

    result = registry.invoke("data_lookup", {"ticker": "AAPL"})
    assert "Apple" in result
    assert "Market Cap" in result


def test_data_lookup_economic():
    """Test economic data lookup."""
    registry = ToolRegistry()
    register_data_lookup(registry)

    result = registry.invoke("data_lookup", {"metric": "gdp_growth"})
    assert "2.8%" in result


def test_search_mock():
    """Test document search in mock mode."""
    registry = ToolRegistry()
    register_search(registry, retriever=None)

    result = registry.invoke("document_search", {"query": "revenue growth"})
    assert "revenue" in result.lower()


def test_summarizer():
    """Test extractive summarization."""
    registry = ToolRegistry()
    register_summarizer(registry, llm=None)

    text = (
        "Revenue grew 15% to $94.8 billion. Operating margins expanded "
        "230 basis points. EPS beat estimates by 8%. The company increased "
        "its dividend by 10% and announced a $50B buyback program."
    )
    result = registry.invoke("summarizer", {"text": text, "max_length": 50})
    assert len(result) > 0


def test_tool_schemas():
    """Test tool schema generation for LLM consumption."""
    registry = ToolRegistry()
    register_calculator(registry)
    register_data_lookup(registry)

    schemas = registry.get_tool_schemas()
    assert len(schemas) == 2
    assert all("name" in s for s in schemas)
    assert all("description" in s for s in schemas)
    assert all("parameters" in s for s in schemas)


if __name__ == "__main__":
    test_tool_registry()
    test_calculator_cagr()
    test_calculator_pe()
    test_calculator_evaluate()
    test_data_lookup_company()
    test_data_lookup_economic()
    test_search_mock()
    test_summarizer()
    test_tool_schemas()
    print("All tools tests passed! ✅")
