"""
Evaluation Script
=================

Runs the FinAgent evaluation suite against the built-in financial
reasoning benchmark and generates a detailed report.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.llm.mock_llm import MockFinancialLLM
from finagent.agent.base import FinancialAgent
from finagent.evaluation.benchmarks import BenchmarkLoader
from finagent.evaluation.runner import EvaluationRunner


def main():
    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + "  FinAgent Evaluation Suite".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    # Initialize
    llm = MockFinancialLLM(reasoning_steps=3)
    agent = FinancialAgent(llm=llm, max_steps=5, enable_planning=False)

    # Load benchmark
    loader = BenchmarkLoader()
    benchmark = loader.load_builtin()
    print(f"\nLoaded benchmark: {benchmark.name} ({benchmark.size} questions)")
    print(f"Available benchmarks: {loader.list_available()}")

    # Run evaluation
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "evaluation_results",
    )
    runner = EvaluationRunner(agent=agent, output_dir=output_dir)
    report = runner.run(benchmark, verbose=True)

    # Print report
    print("\n" + report.to_markdown())

    print(f"\nResults saved to: {output_dir}/")


if __name__ == "__main__":
    main()
