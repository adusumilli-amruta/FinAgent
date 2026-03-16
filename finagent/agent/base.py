"""
ReAct-style Financial Agent with multi-tool reasoning.

Implements the Reasoning + Acting (ReAct) paradigm for autonomous
financial research. The agent iterates through Thought → Action →
Observation cycles, using tools to gather information and reason
toward a final answer.

Reference: Yao et al., "ReAct: Synergizing Reasoning and Acting
in Language Models" (ICLR 2023).
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from finagent.llm.base import BaseLLM
from finagent.agent.memory import AgentMemory
from finagent.agent.planner import HierarchicalPlanner, TaskStatus
from finagent.agent.tools.registry import ToolRegistry
from finagent.agent.tools.calculator import register_calculator
from finagent.agent.tools.search import register_search
from finagent.agent.tools.data_lookup import register_data_lookup
from finagent.agent.tools.summarizer import register_summarizer

logger = logging.getLogger(__name__)


@dataclass
class ReasoningStep:
    """A single step in the agent's reasoning chain."""
    step_number: int
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    is_final: bool = False

    def to_string(self) -> str:
        parts = [f"Step {self.step_number}:"]
        if self.thought:
            parts.append(f"  Thought: {self.thought}")
        if self.action:
            parts.append(f"  Action: {self.action}")
        if self.action_input:
            parts.append(f"  Action Input: {self.action_input}")
        if self.observation:
            parts.append(f"  Observation: {self.observation[:300]}...")
        return "\n".join(parts)


@dataclass
class AgentResponse:
    """Complete agent response with reasoning trace."""
    answer: str
    reasoning_steps: list[ReasoningStep]
    plan_summary: str = ""
    total_steps: int = 0
    tools_used: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def reasoning_trace(self) -> str:
        return "\n\n".join(step.to_string() for step in self.reasoning_steps)


# ---------------------------------------------------------------------------
# System prompt for the ReAct agent
# ---------------------------------------------------------------------------
_REACT_SYSTEM_PROMPT = """You are FinAgent, an expert financial research AI agent.
You answer questions by reasoning step-by-step and using tools to gather information.

Follow this exact format for each step:
Thought: [your reasoning about what to do next]
Action: [tool name to use]
Action Input: [JSON arguments for the tool]

When you have enough information to answer, use:
Thought: [final reasoning]
Final Answer: [your comprehensive answer]

Available Tools:
{tools}

Important Rules:
1. Always start with a Thought before taking an action.
2. Use tools to gather real data — don't make up numbers.
3. Cite your sources when providing financial data.
4. If a tool fails, try a different approach.
5. Keep reasoning focused and concise."""

_REACT_PROMPT = """Previous Steps:
{history}

Question: {question}

Continue reasoning from where you left off. Remember the format:
Thought: [reasoning]
Action: [tool] / Final Answer: [answer]"""


class FinancialAgent:
    """
    ReAct-style financial research agent with tool calling.

    Implements multi-step reasoning with tool calling for autonomous
    financial analysis. Features include:
      - ReAct (Thought → Action → Observation) reasoning loop
      - Multi-tool calling (calculator, search, data lookup, summarizer)
      - Persistent memory across interactions
      - Hierarchical planning for complex queries

    Args:
        llm: Language model backend.
        max_steps: Maximum reasoning steps per query.
        enable_planning: Use hierarchical planner for complex queries.
        enable_memory: Enable persistent memory system.
        retriever: Optional RAG retriever for document search tool.
    """

    def __init__(
        self,
        llm: BaseLLM,
        max_steps: int = 10,
        enable_planning: bool = True,
        enable_memory: bool = True,
        retriever: Any = None,
    ):
        self.llm = llm
        self.max_steps = max_steps
        self.enable_planning = enable_planning

        # Set up tool registry
        self.tool_registry = ToolRegistry()
        register_calculator(self.tool_registry)
        register_search(self.tool_registry, retriever=retriever)
        register_data_lookup(self.tool_registry)
        register_summarizer(self.tool_registry, llm=llm)

        # Memory
        self.memory = AgentMemory() if enable_memory else None

        # Planner
        self.planner = (
            HierarchicalPlanner(llm=llm) if enable_planning else None
        )

    def run(self, question: str) -> AgentResponse:
        """
        Execute a complete reasoning chain for a financial question.

        Iterates through ReAct cycles until a final answer is reached
        or max_steps is exceeded.

        Args:
            question: The financial question or research task.

        Returns:
            AgentResponse with answer and full reasoning trace.
        """
        logger.info(f"Agent processing: {question[:100]}...")

        # Optional: create execution plan
        plan_summary = ""
        if self.planner:
            plan = self.planner.create_plan(
                question, self.tool_registry.tool_names
            )
            plan_summary = plan.to_string()
            logger.info(f"Plan created:\n{plan_summary}")

        # ReAct reasoning loop
        steps: list[ReasoningStep] = []
        tools_used: list[str] = []
        history = ""
        answer = ""

        for step_num in range(1, self.max_steps + 1):
            step = ReasoningStep(step_number=step_num)

            # Generate next reasoning step
            tools_desc = self.tool_registry.get_tool_descriptions()
            system_prompt = _REACT_SYSTEM_PROMPT.format(tools=tools_desc)
            prompt = _REACT_PROMPT.format(history=history, question=question)

            response = self.llm.generate_with_tools(
                prompt=prompt,
                tools=self.tool_registry.get_tool_schemas(),
                system_prompt=system_prompt,
            )

            # Parse response
            parsed = self._parse_response(response.text)
            step.thought = parsed.get("thought", "")
            step.action = parsed.get("action", "")
            step.action_input = parsed.get("action_input", "")

            # Check for final answer
            if "final_answer" in parsed:
                step.is_final = True
                answer = parsed["final_answer"]
                steps.append(step)

                if self.memory:
                    self.memory.add_short_term(
                        content=f"Final Answer: {answer}",
                        entry_type="result",
                        step=step_num,
                    )
                break

            # Execute tool action
            if step.action and step.action in self.tool_registry:
                try:
                    args = self._parse_action_input(step.action_input)
                    observation = self.tool_registry.invoke(step.action, args)
                    step.observation = str(observation)
                    tools_used.append(step.action)
                except Exception as e:
                    step.observation = f"Error: {str(e)}"
                    logger.warning(f"Tool error at step {step_num}: {e}")
            elif step.action:
                step.observation = f"Unknown tool: {step.action}"

            # Update memory
            if self.memory:
                self.memory.add_short_term(
                    content=step.to_string(),
                    entry_type="reasoning",
                    step=step_num,
                )

            steps.append(step)

            # Update history for next iteration
            history += f"\n{step.to_string()}\n"

        # If no final answer was reached, compile from observations
        if not answer:
            answer = self._compile_answer(steps, question)

        return AgentResponse(
            answer=answer,
            reasoning_steps=steps,
            plan_summary=plan_summary,
            total_steps=len(steps),
            tools_used=list(set(tools_used)),
            metadata={
                "question": question,
                "max_steps": self.max_steps,
                "memory_stats": self.memory.get_stats() if self.memory else {},
            },
        )

    # ---- response parsing -------------------------------------------------

    @staticmethod
    def _parse_response(text: str) -> dict[str, str]:
        """Parse a ReAct-format response into structured components."""
        result = {}

        # Extract thought
        thought_match = re.search(r"Thought:\s*(.+?)(?=\n(?:Action|Final Answer)|\Z)", text, re.DOTALL)
        if thought_match:
            result["thought"] = thought_match.group(1).strip()

        # Check for Final Answer
        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            result["final_answer"] = final_match.group(1).strip()
            return result

        # Extract action
        action_match = re.search(r"Action:\s*(\w+)", text)
        if action_match:
            result["action"] = action_match.group(1).strip()

        # Extract action input
        input_match = re.search(r"Action Input:\s*(.+?)(?=\n|$)", text, re.DOTALL)
        if input_match:
            result["action_input"] = input_match.group(1).strip()

        return result

    @staticmethod
    def _parse_action_input(input_str: str) -> dict:
        """Parse action input string (JSON or key=value pairs)."""
        try:
            return json.loads(input_str)
        except (json.JSONDecodeError, TypeError):
            # Try key=value format
            result = {}
            for pair in input_str.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    result[k.strip()] = v.strip().strip("'\"")
            return result if result else {"query": input_str}

    def _compile_answer(self, steps: list[ReasoningStep], question: str) -> str:
        """Compile a final answer from accumulated reasoning steps."""
        observations = [s.observation for s in steps if s.observation]
        if observations:
            context = "\n".join(observations[-3:])  # Use last 3 observations
            prompt = (
                f"Based on the following research findings, provide a concise "
                f"answer to: {question}\n\nFindings:\n{context}\n\nAnswer:"
            )
            response = self.llm.generate(prompt=prompt)
            return response.text

        return "I was unable to gather sufficient information to answer this question. Please try rephrasing or breaking it into simpler sub-questions."
