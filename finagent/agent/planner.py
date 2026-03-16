"""
Hierarchical task planner for multi-step financial reasoning.

Decomposes complex queries into executable sub-tasks and manages
plan execution with dynamic replanning capabilities.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from finagent.llm.base import BaseLLM


class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    REPLANNED = "replanned"


@dataclass
class SubTask:
    """A single sub-task in a hierarchical plan."""
    task_id: int
    description: str
    tool_hint: str = ""  # Suggested tool to use
    dependencies: list[int] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[str] = None

    def __repr__(self) -> str:
        dep_str = f" (deps: {self.dependencies})" if self.dependencies else ""
        return f"SubTask({self.task_id}: {self.description} [{self.status.value}]{dep_str})"


@dataclass
class Plan:
    """A hierarchical execution plan."""
    goal: str
    sub_tasks: list[SubTask]
    depth: int = 0
    revision: int = 0

    @property
    def is_complete(self) -> bool:
        return all(t.status == TaskStatus.COMPLETED for t in self.sub_tasks)

    @property
    def progress(self) -> float:
        if not self.sub_tasks:
            return 1.0
        done = sum(1 for t in self.sub_tasks if t.status == TaskStatus.COMPLETED)
        return done / len(self.sub_tasks)

    def next_task(self) -> Optional[SubTask]:
        """Get the next executable task (all dependencies met)."""
        completed_ids = {
            t.task_id for t in self.sub_tasks if t.status == TaskStatus.COMPLETED
        }
        for task in self.sub_tasks:
            if task.status == TaskStatus.PENDING:
                if all(d in completed_ids for d in task.dependencies):
                    return task
        return None

    def to_string(self) -> str:
        """Format plan as a readable string."""
        lines = [f"Plan: {self.goal} (revision {self.revision})"]
        for t in self.sub_tasks:
            status_icon = {
                TaskStatus.PENDING: "○",
                TaskStatus.IN_PROGRESS: "◐",
                TaskStatus.COMPLETED: "●",
                TaskStatus.FAILED: "✗",
                TaskStatus.REPLANNED: "↺",
            }.get(t.status, "?")
            lines.append(f"  {status_icon} Step {t.task_id}: {t.description}")
            if t.tool_hint:
                lines.append(f"    → Tool: {t.tool_hint}")
        lines.append(f"  Progress: {self.progress:.0%}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plan generation prompt
# ---------------------------------------------------------------------------
_PLAN_PROMPT = """You are a financial research planning agent. Given a complex query,
decompose it into a sequence of numbered sub-tasks that can be executed with available tools.

Available tools:
{tools}

Query: {query}

Create a plan with 3-6 sub-tasks. For each sub-task, specify:
- A clear description of what to do
- Which tool to use (if applicable)
- Dependencies on previous steps (if any)

Format each step as:
STEP N: [description] | TOOL: [tool_name] | DEPS: [comma-separated step numbers or none]

Plan:"""


class HierarchicalPlanner:
    """
    Multi-step task planner with dynamic replanning.

    Decomposes complex financial queries into executable sub-tasks,
    tracks execution progress, and supports replanning when
    intermediate results change the optimal strategy.

    Args:
        llm: Language model for plan generation.
        max_plan_depth: Maximum nesting depth for sub-plans.
        enable_replanning: Allow dynamic plan revision.
    """

    def __init__(
        self,
        llm: BaseLLM,
        max_plan_depth: int = 3,
        enable_replanning: bool = True,
    ):
        self.llm = llm
        self.max_plan_depth = max_plan_depth
        self.enable_replanning = enable_replanning

    def create_plan(
        self,
        query: str,
        available_tools: list[str],
    ) -> Plan:
        """
        Generate an execution plan for a complex query.

        Uses the LLM to decompose the query into sub-tasks with
        tool assignments and dependency tracking.

        Args:
            query: The complex financial question or task.
            available_tools: List of available tool names.

        Returns:
            Plan with ordered sub-tasks.
        """
        tools_str = ", ".join(available_tools) if available_tools else "none"
        prompt = _PLAN_PROMPT.format(tools=tools_str, query=query)

        response = self.llm.generate(prompt=prompt)
        sub_tasks = self._parse_plan(response.text, query)

        # Fallback: create a default plan if parsing fails
        if not sub_tasks:
            sub_tasks = self._default_plan(query, available_tools)

        return Plan(goal=query, sub_tasks=sub_tasks)

    def replan(
        self,
        plan: Plan,
        observation: str,
        available_tools: list[str],
    ) -> Plan:
        """
        Revise a plan based on new observations.

        Keeps completed tasks and regenerates remaining ones
        based on intermediate results.
        """
        if not self.enable_replanning:
            return plan

        completed = [t for t in plan.sub_tasks if t.status == TaskStatus.COMPLETED]
        remaining_query = (
            f"Original goal: {plan.goal}\n"
            f"Completed steps: {[t.description for t in completed]}\n"
            f"New observation: {observation}\n"
            f"What should be done next?"
        )

        new_plan = self.create_plan(remaining_query, available_tools)
        new_plan.revision = plan.revision + 1

        # Preserve completed tasks
        for old_task in completed:
            old_task.status = TaskStatus.COMPLETED
        new_plan.sub_tasks = completed + new_plan.sub_tasks

        # Re-number tasks
        for i, task in enumerate(new_plan.sub_tasks):
            task.task_id = i + 1

        return new_plan

    # ---- parsing ----------------------------------------------------------

    def _parse_plan(self, response: str, goal: str) -> list[SubTask]:
        """Parse LLM response into structured sub-tasks."""
        import re

        sub_tasks = []
        pattern = r"STEP\s+(\d+):\s*(.+?)(?:\|\s*TOOL:\s*(\w+))?(?:\|\s*DEPS:\s*([\d,\s]+|none))?\s*$"

        for line in response.strip().split("\n"):
            match = re.match(pattern, line.strip(), re.IGNORECASE)
            if match:
                task_id = int(match.group(1))
                description = match.group(2).strip()
                tool_hint = (match.group(3) or "").strip()
                deps_str = (match.group(4) or "").strip().lower()

                deps = []
                if deps_str and deps_str != "none":
                    deps = [int(d.strip()) for d in deps_str.split(",") if d.strip().isdigit()]

                sub_tasks.append(SubTask(
                    task_id=task_id,
                    description=description,
                    tool_hint=tool_hint,
                    dependencies=deps,
                ))

        return sub_tasks

    def _default_plan(self, query: str, tools: list[str]) -> list[SubTask]:
        """Generate a sensible default plan when LLM parsing fails."""
        sub_tasks = [
            SubTask(
                task_id=1,
                description=f"Search for relevant financial documents about: {query[:100]}",
                tool_hint="document_search" if "document_search" in tools else "",
            ),
            SubTask(
                task_id=2,
                description="Look up relevant financial data and metrics",
                tool_hint="data_lookup" if "data_lookup" in tools else "",
                dependencies=[1],
            ),
            SubTask(
                task_id=3,
                description="Perform any necessary financial calculations",
                tool_hint="calculator" if "calculator" in tools else "",
                dependencies=[1, 2],
            ),
            SubTask(
                task_id=4,
                description="Synthesize findings into a comprehensive answer",
                tool_hint="summarizer" if "summarizer" in tools else "",
                dependencies=[1, 2, 3],
            ),
        ]
        return sub_tasks
