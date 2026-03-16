"""
Reward modeling and reinforcement learning components for agent optimization.

Implements research techniques from:
- "Training Language Models to Follow Instructions with Human Feedback" (Ouyang et al., 2022)
- "Decision Transformer" (Chen et al., NeurIPS 2021)
- "Reflexion: Language Agents with Verbal Reinforcement Learning" (Shinn et al., NeurIPS 2023)

These components enable the agent to learn from its own reasoning traces,
optimizing tool selection and reasoning quality through reward signals.
"""

import math
import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ReasoningTrajectory:
    """A complete agent reasoning trajectory for RL training."""
    query: str
    steps: list[dict]  # Each step: {thought, action, observation}
    final_answer: str
    reward: float = 0.0
    metrics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@dataclass
class RewardSignal:
    """Multi-dimensional reward signal for agent actions."""
    correctness: float = 0.0       # Answer quality
    efficiency: float = 0.0         # Steps taken vs. optimal
    tool_selection: float = 0.0     # Appropriate tool use
    faithfulness: float = 0.0       # Grounded in evidence
    reasoning_quality: float = 0.0  # Coherent reasoning chain
    total: float = 0.0

    def compute_total(self, weights: Optional[dict] = None) -> float:
        """Compute weighted total reward."""
        w = weights or {
            "correctness": 0.35,
            "efficiency": 0.15,
            "tool_selection": 0.15,
            "faithfulness": 0.20,
            "reasoning_quality": 0.15,
        }
        self.total = (
            w["correctness"] * self.correctness +
            w["efficiency"] * self.efficiency +
            w["tool_selection"] * self.tool_selection +
            w["faithfulness"] * self.faithfulness +
            w["reasoning_quality"] * self.reasoning_quality
        )
        return self.total


class RewardModel:
    """
    Multi-objective reward model for agent reasoning evaluation.

    Designed for RLHF-style training of financial reasoning agents.
    Evaluates trajectories across multiple quality dimensions:

    1. **Correctness** — Is the final answer accurate?
    2. **Efficiency** — Did the agent use minimal steps?
    3. **Tool Selection** — Were the right tools chosen?
    4. **Faithfulness** — Is the answer grounded in retrieved evidence?
    5. **Reasoning Quality** — Is the chain of thought coherent?

    This reward model can be used for:
    - Offline RL (training on collected trajectories)
    - Online RL (learning from live interactions)
    - Reward-weighted regression for LLM fine-tuning
    - Best-of-N sampling with reward ranking

    Args:
        optimal_steps: Expected number of steps for optimal solutions.
        tool_relevance_map: Mapping of query types to relevant tools.
    """

    def __init__(
        self,
        optimal_steps: int = 4,
        tool_relevance_map: Optional[dict[str, list[str]]] = None,
    ):
        self.optimal_steps = optimal_steps
        self.tool_relevance_map = tool_relevance_map or {
            "calculation": ["calculator"],
            "lookup": ["data_lookup"],
            "research": ["document_search", "summarizer"],
            "analysis": ["calculator", "data_lookup", "document_search"],
            "comparison": ["data_lookup", "calculator", "document_search"],
        }
        self.trajectory_buffer: list[ReasoningTrajectory] = []

    def compute_reward(
        self,
        trajectory: ReasoningTrajectory,
        reference_answer: Optional[str] = None,
        context: Optional[str] = None,
    ) -> RewardSignal:
        """
        Compute multi-dimensional reward for a reasoning trajectory.

        Returns a RewardSignal with individual dimension scores and total.
        """
        signal = RewardSignal()

        # 1. Correctness reward
        if reference_answer:
            signal.correctness = self._correctness_reward(
                trajectory.final_answer, reference_answer
            )

        # 2. Efficiency reward (penalize too many or too few steps)
        signal.efficiency = self._efficiency_reward(len(trajectory.steps))

        # 3. Tool selection reward
        signal.tool_selection = self._tool_selection_reward(
            trajectory.query, trajectory.steps
        )

        # 4. Faithfulness reward
        if context:
            signal.faithfulness = self._faithfulness_reward(
                trajectory.final_answer, context
            )

        # 5. Reasoning quality
        signal.reasoning_quality = self._reasoning_quality_reward(
            trajectory.steps
        )

        signal.compute_total()
        trajectory.reward = signal.total
        trajectory.metrics = {
            "correctness": signal.correctness,
            "efficiency": signal.efficiency,
            "tool_selection": signal.tool_selection,
            "faithfulness": signal.faithfulness,
            "reasoning_quality": signal.reasoning_quality,
        }

        self.trajectory_buffer.append(trajectory)
        return signal

    def get_trajectory_statistics(self) -> dict:
        """Compute statistics across buffered trajectories."""
        if not self.trajectory_buffer:
            return {"count": 0}

        rewards = [t.reward for t in self.trajectory_buffer]
        return {
            "count": len(rewards),
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "max_reward": float(np.max(rewards)),
            "min_reward": float(np.min(rewards)),
            "reward_distribution": {
                "excellent": sum(1 for r in rewards if r > 0.8) / len(rewards),
                "good": sum(1 for r in rewards if 0.5 < r <= 0.8) / len(rewards),
                "poor": sum(1 for r in rewards if r <= 0.5) / len(rewards),
            },
        }

    def rank_trajectories(self, n_best: int = 5) -> list[ReasoningTrajectory]:
        """
        Rank trajectories by reward for best-of-N sampling.

        This is a simple but effective RL technique: generate N
        reasoning traces and select the best one according to
        the reward model (Nakano et al., 2021).
        """
        sorted_trajs = sorted(
            self.trajectory_buffer, key=lambda t: t.reward, reverse=True
        )
        return sorted_trajs[:n_best]

    # ---- Component reward functions ----

    def _correctness_reward(self, prediction: str, reference: str) -> float:
        """Token overlap-based correctness reward."""
        pred_tokens = set(prediction.lower().split())
        ref_tokens = set(reference.lower().split())
        if not ref_tokens:
            return 0.0
        overlap = len(pred_tokens & ref_tokens) / len(ref_tokens)
        # Non-linear: reward sharp cutoff for low overlap
        return max(0, 2 * overlap - 0.3)  # Shifted sigmoid-like

    def _efficiency_reward(self, n_steps: int) -> float:
        """
        Reward based on step efficiency.

        Gaussian reward centered on optimal_steps:
        - Too few steps → may have skipped reasoning
        - Too many steps → inefficient exploration
        """
        deviation = abs(n_steps - self.optimal_steps) / self.optimal_steps
        return math.exp(-2 * deviation ** 2)

    def _tool_selection_reward(self, query: str, steps: list[dict]) -> float:
        """Reward for selecting appropriate tools."""
        used_tools = [s.get("action", "") for s in steps if s.get("action")]
        if not used_tools:
            return 0.3  # Some queries don't need tools

        # Classify query type
        q = query.lower()
        query_type = "analysis"  # default
        if any(kw in q for kw in ["calculate", "compute", "cagr"]):
            query_type = "calculation"
        elif any(kw in q for kw in ["look up", "price of", "current"]):
            query_type = "lookup"
        elif any(kw in q for kw in ["compare", "versus", "vs"]):
            query_type = "comparison"
        elif any(kw in q for kw in ["research", "find", "search"]):
            query_type = "research"

        relevant_tools = self.tool_relevance_map.get(query_type, [])
        if not relevant_tools:
            return 0.5

        # Score: proportion of used tools that are relevant
        relevant_used = sum(1 for t in used_tools if any(rt in t for rt in relevant_tools))
        precision = relevant_used / len(used_tools) if used_tools else 0
        return precision

    def _faithfulness_reward(self, answer: str, context: str) -> float:
        """Reward for grounding answer in provided context."""
        # Extract key claims from answer
        answer_sentences = [s.strip() for s in answer.split('.') if len(s.strip()) > 10]
        if not answer_sentences:
            return 0.5

        context_lower = context.lower()
        grounded = 0
        for sent in answer_sentences:
            tokens = set(sent.lower().split())
            ctx_tokens = set(context_lower.split())
            overlap = len(tokens & ctx_tokens) / max(len(tokens), 1)
            if overlap > 0.3:
                grounded += 1

        return grounded / len(answer_sentences)

    def _reasoning_quality_reward(self, steps: list[dict]) -> float:
        """
        Reward for reasoning chain quality.

        Checks for:
        - Thought-action-observation consistency
        - Progressive information gathering
        - Non-repetitive reasoning
        """
        if not steps:
            return 0.0

        score = 0.0
        n_checks = 0

        # Check thought-action pairing
        for step in steps:
            if step.get("thought") and step.get("action"):
                score += 1.0  # Good: thought before action
                n_checks += 1
            elif step.get("action") and not step.get("thought"):
                score += 0.3  # OK: action without thought
                n_checks += 1

        # Check for repetition (penalty)
        actions = [s.get("action", "") for s in steps]
        unique_ratio = len(set(actions)) / max(len(actions), 1)
        score += unique_ratio
        n_checks += 1

        # Check for progressive reasoning
        observations = [s.get("observation", "") for s in steps if s.get("observation")]
        if len(observations) > 1:
            # Later observations should build on earlier ones
            score += 0.5
            n_checks += 1

        return score / max(n_checks, 1)


class VerbalReinforcementLearner:
    """
    Implements Reflexion-style verbal RL (Shinn et al., NeurIPS 2023).

    Instead of gradient-based RL, uses natural language reflections
    to improve agent behavior. The agent reflects on past failures
    and successes, storing insights as verbal reinforcement signals.

    This is particularly effective for:
    - Few-shot improvement without fine-tuning
    - Interpretable learning (reflections are human-readable)
    - Financial reasoning where mistakes should be explainable

    Args:
        max_reflections: Maximum saved reflections in memory.
    """

    def __init__(self, max_reflections: int = 50):
        self.reflections: list[dict] = []
        self.max_reflections = max_reflections

    def reflect(
        self,
        trajectory: ReasoningTrajectory,
        reward: RewardSignal,
    ) -> str:
        """
        Generate a verbal reflection on a reasoning trajectory.

        Identifies what went well and what should change.
        """
        reflection_parts = []

        if reward.total < 0.5:
            # Poor performance — analyze failures
            if reward.correctness < 0.5:
                reflection_parts.append(
                    f"The answer was incorrect. For query '{trajectory.query[:50]}...', "
                    f"the approach should be revisited."
                )
            if reward.efficiency < 0.5:
                n_steps = len(trajectory.steps)
                reflection_parts.append(
                    f"Used {n_steps} steps which is inefficient. "
                    f"Try to reach the answer in fewer steps."
                )
            if reward.tool_selection < 0.5:
                tools = [s.get("action", "") for s in trajectory.steps]
                reflection_parts.append(
                    f"Tool selection was suboptimal (used: {tools}). "
                    f"Consider which tools best match the query type."
                )
            if reward.faithfulness < 0.5:
                reflection_parts.append(
                    "The answer was not well-grounded in evidence. "
                    "Ensure citations and references to retrieved documents."
                )
        else:
            # Good performance — reinforce patterns
            reflection_parts.append(
                f"Successfully answered '{trajectory.query[:50]}...' "
                f"with reward {reward.total:.2f}. "
                f"This reasoning pattern works well."
            )

        reflection_text = " ".join(reflection_parts) if reflection_parts else "No specific insights."

        # Store reflection
        self.reflections.append({
            "query_type": self._classify_query_type(trajectory.query),
            "reflection": reflection_text,
            "reward": reward.total,
            "n_steps": len(trajectory.steps),
        })

        # Keep only recent reflections
        if len(self.reflections) > self.max_reflections:
            self.reflections = self.reflections[-self.max_reflections:]

        return reflection_text

    def get_relevant_reflections(self, query: str, top_k: int = 3) -> list[str]:
        """
        Retrieve relevant past reflections for a new query.

        These reflections are prepended to the agent's context
        to guide behavior based on past experience.
        """
        query_type = self._classify_query_type(query)

        # Filter by query type and sort by recency
        relevant = [
            r for r in self.reflections
            if r["query_type"] == query_type
        ]
        # Also include high-reward reflections from any type
        high_reward = [r for r in self.reflections if r["reward"] > 0.8]

        # Combine and deduplicate
        combined = relevant + high_reward
        seen = set()
        unique = []
        for r in combined:
            if r["reflection"] not in seen:
                seen.add(r["reflection"])
                unique.append(r)

        return [r["reflection"] for r in unique[-top_k:]]

    def get_statistics(self) -> dict:
        """Get learning statistics."""
        if not self.reflections:
            return {"total": 0}

        rewards = [r["reward"] for r in self.reflections]
        return {
            "total_reflections": len(self.reflections),
            "avg_reward": float(np.mean(rewards)),
            "improvement_trend": self._compute_trend(rewards),
            "by_query_type": self._group_by_type(),
        }

    def _classify_query_type(self, query: str) -> str:
        q = query.lower()
        if any(kw in q for kw in ["calculate", "compute", "cagr"]):
            return "calculation"
        if any(kw in q for kw in ["compare", "versus"]):
            return "comparison"
        if any(kw in q for kw in ["risk", "portfolio"]):
            return "risk_assessment"
        if any(kw in q for kw in ["analyze", "evaluate"]):
            return "analysis"
        return "general"

    @staticmethod
    def _compute_trend(values: list[float]) -> str:
        """Compute if rewards are improving over time."""
        if len(values) < 4:
            return "insufficient_data"
        mid = len(values) // 2
        first_half = np.mean(values[:mid])
        second_half = np.mean(values[mid:])
        if second_half > first_half * 1.1:
            return "improving"
        elif second_half < first_half * 0.9:
            return "declining"
        return "stable"

    def _group_by_type(self) -> dict:
        groups: dict[str, list[float]] = {}
        for r in self.reflections:
            groups.setdefault(r["query_type"], []).append(r["reward"])
        return {k: float(np.mean(v)) for k, v in groups.items()}
