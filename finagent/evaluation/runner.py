"""
Evaluation runner with reporting and comparative analysis.

Orchestrates benchmark execution, collects metrics, and generates
formatted evaluation reports.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from finagent.agent.base import FinancialAgent
from finagent.evaluation.benchmarks import Benchmark, BenchmarkQuestion
from finagent.evaluation.metrics import EvaluationMetrics


@dataclass
class QuestionResult:
    """Result for a single benchmark question."""
    question_id: str
    question: str
    reference_answer: str
    predicted_answer: str
    metrics: dict[str, float]
    reasoning_steps: int
    tools_used: list[str]
    latency_seconds: float

    @property
    def passed(self) -> bool:
        return self.metrics.get("f1", 0) > 0.3 or self.metrics.get("numerical_accuracy", 0) > 0.8


@dataclass
class EvaluationReport:
    """Complete evaluation report."""
    benchmark_name: str
    results: list[QuestionResult]
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.passed) / len(self.results)

    def to_markdown(self) -> str:
        """Generate a markdown evaluation report."""
        lines = [
            f"# Evaluation Report: {self.benchmark_name}",
            "",
            "## Summary",
            f"- **Total Questions**: {len(self.results)}",
            f"- **Pass Rate**: {self.pass_rate:.1%}",
            f"- **Avg Latency**: {self.metadata.get('avg_latency', 0):.2f}s",
            "",
            "## Aggregate Metrics",
            "| Metric | Score |",
            "|--------|-------|",
        ]
        for metric, score in self.aggregate_metrics.items():
            lines.append(f"| {metric.replace('_', ' ').title()} | {score:.3f} |")

        lines.extend(["", "## Per-Question Results", ""])

        for r in self.results:
            status = "✅" if r.passed else "❌"
            lines.append(f"### {status} {r.question_id}")
            lines.append(f"**Q**: {r.question}")
            lines.append(f"**Expected**: {r.reference_answer[:200]}")
            lines.append(f"**Predicted**: {r.predicted_answer[:200]}")
            lines.append(f"**Steps**: {r.reasoning_steps} | **Tools**: {', '.join(r.tools_used) or 'none'}")
            metrics_str = " | ".join(f"{k}: {v:.3f}" for k, v in r.metrics.items())
            lines.append(f"**Metrics**: {metrics_str}")
            lines.append("")

        return "\n".join(lines)

    def to_json(self) -> str:
        """Serialize report to JSON."""
        return json.dumps({
            "benchmark": self.benchmark_name,
            "pass_rate": self.pass_rate,
            "aggregate_metrics": self.aggregate_metrics,
            "results": [
                {
                    "question_id": r.question_id,
                    "passed": r.passed,
                    "metrics": r.metrics,
                    "latency": r.latency_seconds,
                }
                for r in self.results
            ],
            "metadata": self.metadata,
        }, indent=2)


class EvaluationRunner:
    """
    Evaluation runner for benchmarking agent performance.

    Executes a benchmark against a FinancialAgent, collects metrics,
    and generates formatted reports.

    Args:
        agent: The financial agent to evaluate.
        output_dir: Directory for evaluation results.
    """

    def __init__(
        self,
        agent: FinancialAgent,
        output_dir: Optional[str] = None,
    ):
        self.agent = agent
        self.output_dir = Path(output_dir) if output_dir else None
        self.metrics = EvaluationMetrics()

    def run(
        self,
        benchmark: Benchmark,
        max_questions: Optional[int] = None,
        verbose: bool = True,
    ) -> EvaluationReport:
        """
        Run evaluation on a benchmark dataset.

        Args:
            benchmark: Benchmark to evaluate.
            max_questions: Limit number of questions (for quick testing).
            verbose: Print progress during evaluation.

        Returns:
            EvaluationReport with results and metrics.
        """
        questions = benchmark.questions[:max_questions] if max_questions else benchmark.questions
        results: list[QuestionResult] = []

        if verbose:
            print(f"\n{'='*60}")
            print(f"  Evaluating: {benchmark.name}")
            print(f"  Questions: {len(questions)}")
            print(f"{'='*60}\n")

        for i, question in enumerate(questions, 1):
            if verbose:
                print(f"  [{i}/{len(questions)}] {question.question[:60]}...", end=" ")

            result = self._evaluate_question(question)
            results.append(result)

            if verbose:
                status = "✅" if result.passed else "❌"
                print(f"{status} (F1: {result.metrics.get('f1', 0):.2f}, "
                      f"{result.latency_seconds:.1f}s)")

        # Compute aggregates
        aggregate = self._compute_aggregates(results)
        avg_latency = sum(r.latency_seconds for r in results) / len(results) if results else 0

        report = EvaluationReport(
            benchmark_name=benchmark.name,
            results=results,
            aggregate_metrics=aggregate,
            metadata={
                "total_questions": len(results),
                "avg_latency": avg_latency,
                "agent_model": self.agent.llm.model_name,
            },
        )

        if verbose:
            print(f"\n{'='*60}")
            print(f"  Pass Rate: {report.pass_rate:.1%}")
            for k, v in aggregate.items():
                print(f"  {k}: {v:.3f}")
            print(f"{'='*60}\n")

        # Save report
        if self.output_dir:
            self._save_report(report)

        return report

    def _evaluate_question(self, question: BenchmarkQuestion) -> QuestionResult:
        """Evaluate a single benchmark question."""
        start_time = time.time()

        # Run agent
        agent_response = self.agent.run(question.question)

        latency = time.time() - start_time

        # Compute metrics
        metrics = self.metrics.compute_all(
            prediction=agent_response.answer,
            reference=question.answer,
            query=question.question,
        )

        return QuestionResult(
            question_id=question.question_id,
            question=question.question,
            reference_answer=question.answer,
            predicted_answer=agent_response.answer,
            metrics=metrics,
            reasoning_steps=agent_response.total_steps,
            tools_used=agent_response.tools_used,
            latency_seconds=latency,
        )

    @staticmethod
    def _compute_aggregates(results: list[QuestionResult]) -> dict[str, float]:
        """Compute aggregate metrics across all results."""
        if not results:
            return {}

        all_metrics: dict[str, list[float]] = {}
        for r in results:
            for k, v in r.metrics.items():
                all_metrics.setdefault(k, []).append(v)

        return {
            f"avg_{k}": sum(vals) / len(vals) for k, vals in all_metrics.items()
        }

    def _save_report(self, report: EvaluationReport) -> None:
        """Save report to output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        md_path = self.output_dir / f"{report.benchmark_name}_report.md"
        with open(md_path, "w") as f:
            f.write(report.to_markdown())

        json_path = self.output_dir / f"{report.benchmark_name}_report.json"
        with open(json_path, "w") as f:
            f.write(report.to_json())
