"""
Financial QA benchmark loader.

Loads and manages evaluation datasets for financial reasoning tasks,
supporting multiple-choice, free-form, and numerical answer formats.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class BenchmarkQuestion:
    """A single benchmark question."""
    question_id: str
    question: str
    answer: str
    category: str = "general"
    difficulty: str = "medium"  # easy, medium, hard
    answer_type: str = "free_form"  # free_form, multiple_choice, numerical
    choices: list[str] = field(default_factory=list)
    context: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Benchmark:
    """A complete benchmark dataset."""
    name: str
    description: str
    questions: list[BenchmarkQuestion]
    version: str = "1.0"
    metadata: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.questions)

    def filter_by_category(self, category: str) -> "Benchmark":
        filtered = [q for q in self.questions if q.category == category]
        return Benchmark(
            name=f"{self.name}_{category}",
            description=f"{self.description} (filtered: {category})",
            questions=filtered,
        )

    def filter_by_difficulty(self, difficulty: str) -> "Benchmark":
        filtered = [q for q in self.questions if q.difficulty == difficulty]
        return Benchmark(
            name=f"{self.name}_{difficulty}",
            description=f"{self.description} (filtered: {difficulty})",
            questions=filtered,
        )


# ---------------------------------------------------------------------------
# Built-in financial QA benchmark
# ---------------------------------------------------------------------------
_BUILTIN_BENCHMARK = [
    {
        "question_id": "fin_001",
        "question": "If a company's revenue grew from $50M to $72M over 3 years, what is the CAGR?",
        "answer": "12.9%",
        "category": "financial_math",
        "difficulty": "easy",
        "answer_type": "numerical",
    },
    {
        "question_id": "fin_002",
        "question": "A company has a stock price of $150 and EPS of $6.25. What is its P/E ratio and how does it compare to the S&P 500 average of 22x?",
        "answer": "The P/E ratio is 24x (150/6.25), which is approximately 9% above the S&P 500 average of 22x, suggesting a slight premium valuation.",
        "category": "valuation",
        "difficulty": "easy",
        "answer_type": "free_form",
    },
    {
        "question_id": "fin_003",
        "question": "Given a portfolio with 60% stocks (expected return 10%, std dev 15%) and 40% bonds (expected return 4%, std dev 5%) with a correlation of 0.2, what is the portfolio's expected return?",
        "answer": "7.6%",
        "category": "portfolio_analysis",
        "difficulty": "medium",
        "answer_type": "numerical",
    },
    {
        "question_id": "fin_004",
        "question": "A company reports operating income of $25M, depreciation of $5M, and capital expenditures of $8M. What is its free cash flow (simplified)?",
        "answer": "Free cash flow = Operating Income + Depreciation - CapEx = $25M + $5M - $8M = $22M",
        "category": "financial_math",
        "difficulty": "easy",
        "answer_type": "numerical",
    },
    {
        "question_id": "fin_005",
        "question": "If the Federal Reserve raises interest rates by 75 basis points, how does this typically affect bond prices, growth stock valuations, and bank profitability? Explain the mechanisms.",
        "answer": "Bond prices decrease as yields rise (inverse relationship). Growth stock valuations decline because higher discount rates reduce the present value of future cash flows. Bank profitability generally increases as net interest margins expand with wider spreads between lending and deposit rates.",
        "category": "macroeconomics",
        "difficulty": "hard",
        "answer_type": "free_form",
    },
    {
        "question_id": "fin_006",
        "question": "What is the difference between Enterprise Value (EV) and Market Capitalization, and why is EV often preferred for valuation multiples?",
        "answer": "EV = Market Cap + Total Debt - Cash. EV is preferred because it represents the total value of a business regardless of capital structure, making it more suitable for comparing companies with different levels of debt and cash.",
        "category": "valuation",
        "difficulty": "medium",
        "answer_type": "free_form",
    },
    {
        "question_id": "fin_007",
        "question": "Calculate the Sharpe Ratio for a portfolio with 12% return, 3% risk-free rate, and 18% standard deviation.",
        "answer": "0.50",
        "category": "portfolio_analysis",
        "difficulty": "easy",
        "answer_type": "numerical",
    },
    {
        "question_id": "fin_008",
        "question": "A company's total debt is $200M and total equity is $500M. What is the Debt/Equity ratio and what does it imply about the company's leverage?",
        "answer": "D/E = 0.4x. This indicates conservative leverage — the company relies more on equity than debt financing. A ratio below 1.0 generally indicates moderate risk.",
        "category": "financial_math",
        "difficulty": "easy",
        "answer_type": "free_form",
    },
    {
        "question_id": "fin_009",
        "question": "Explain how a Retrieval-Augmented Generation (RAG) system can improve financial analysis compared to a standard LLM. Include specific advantages and potential risks.",
        "answer": "RAG improves financial analysis by grounding LLM responses in retrieved factual documents, reducing hallucinations on real-time data, enabling citation of specific sources, and staying current with market information. Risks include retrieval failures leading to incomplete analysis, potential retrieval of outdated documents, and over-reliance on retrieved context without broader reasoning.",
        "category": "ai_finance",
        "difficulty": "hard",
        "answer_type": "free_form",
    },
    {
        "question_id": "fin_010",
        "question": "What are the key components of a DCF (Discounted Cash Flow) model and what are its primary assumptions?",
        "answer": "Key components: projected free cash flows, discount rate (WACC), terminal value, and growth assumptions. Primary assumptions: future cash flows can be estimated, an appropriate discount rate reflects risk, the company continues as a going concern, and the terminal value method (perpetuity growth or exit multiple) is reasonable.",
        "category": "valuation",
        "difficulty": "medium",
        "answer_type": "free_form",
    },
]


class BenchmarkLoader:
    """
    Financial QA benchmark loader with built-in and custom datasets.

    Loads evaluation datasets from JSON files or uses the built-in
    financial reasoning benchmark.

    Args:
        benchmarks_dir: Directory containing benchmark JSON files.
    """

    def __init__(self, benchmarks_dir: Optional[str] = None):
        self.benchmarks_dir = Path(benchmarks_dir) if benchmarks_dir else None

    def load_builtin(self) -> Benchmark:
        """Load the built-in financial reasoning benchmark."""
        questions = [BenchmarkQuestion(**q) for q in _BUILTIN_BENCHMARK]
        return Benchmark(
            name="FinAgent-Bench",
            description="Built-in financial reasoning benchmark covering math, valuation, portfolio analysis, and AI-finance topics.",
            questions=questions,
            version="1.0",
        )

    def load_from_file(self, filepath: str) -> Benchmark:
        """Load a benchmark from a JSON file."""
        path = Path(filepath)
        with open(path) as f:
            data = json.load(f)

        questions = [BenchmarkQuestion(**q) for q in data.get("questions", [])]
        return Benchmark(
            name=data.get("name", path.stem),
            description=data.get("description", ""),
            questions=questions,
            version=data.get("version", "1.0"),
            metadata=data.get("metadata", {}),
        )

    def list_available(self) -> list[str]:
        """List available benchmark files."""
        benchmarks = ["builtin:FinAgent-Bench"]
        if self.benchmarks_dir and self.benchmarks_dir.exists():
            for f in self.benchmarks_dir.glob("*.json"):
                benchmarks.append(f"file:{f.name}")
        return benchmarks
