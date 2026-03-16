"""Tests for the AI agent."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.llm.mock_llm import MockFinancialLLM
from finagent.agent.base import FinancialAgent, AgentResponse
from finagent.agent.memory import AgentMemory
from finagent.agent.planner import HierarchicalPlanner, Plan, TaskStatus


def test_agent_basic_run():
    """Test basic agent execution produces a response."""
    llm = MockFinancialLLM(reasoning_steps=2)
    agent = FinancialAgent(llm=llm, max_steps=5, enable_planning=False)
    response = agent.run("What is AAPL's P/E ratio?")
    assert isinstance(response, AgentResponse)
    assert len(response.answer) > 0
    assert response.total_steps > 0


def test_agent_with_planning():
    """Test agent with hierarchical planning enabled."""
    llm = MockFinancialLLM(reasoning_steps=2)
    agent = FinancialAgent(llm=llm, max_steps=5, enable_planning=True)
    response = agent.run("Analyze market risk factors")
    assert isinstance(response, AgentResponse)


def test_agent_tools_registered():
    """Test all expected tools are registered."""
    llm = MockFinancialLLM()
    agent = FinancialAgent(llm=llm)
    expected = {"calculator", "document_search", "data_lookup", "summarizer"}
    assert expected == set(agent.tool_registry.tool_names)


def test_memory_operations():
    """Test memory add and retrieve operations."""
    memory = AgentMemory(short_term_window=5, long_term_capacity=100)

    memory.add_short_term("Test observation", "observation", step=1)
    memory.add_short_term("Test thought", "thought", step=2)

    context = memory.get_short_term_context()
    assert "Test observation" in context
    assert "Test thought" in context

    stats = memory.get_stats()
    assert stats["short_term_entries"] == 2


def test_working_memory():
    """Test working memory state management."""
    memory = AgentMemory()
    memory.set_working("test_key", "test_value")
    assert memory.get_working("test_key") == "test_value"
    assert memory.get_working("missing_key", "default") == "default"

    memory.mark_step_complete("step 1 done")
    assert "step 1 done" in memory.get_working("completed_steps")

    memory.clear_working()
    assert memory.get_working("completed_steps") == []


def test_planner():
    """Test hierarchical planner creates valid plans."""
    llm = MockFinancialLLM()
    planner = HierarchicalPlanner(llm=llm)
    plan = planner.create_plan(
        "Analyze AAPL stock",
        ["calculator", "document_search", "data_lookup"],
    )
    assert isinstance(plan, Plan)
    assert len(plan.sub_tasks) > 0
    assert plan.progress == 0.0  # Nothing completed yet


def test_plan_execution_tracking():
    """Test plan tracks task completion."""
    llm = MockFinancialLLM()
    planner = HierarchicalPlanner(llm=llm)
    plan = planner.create_plan("Test query", ["calculator"])

    task = plan.next_task()
    assert task is not None
    task.status = TaskStatus.COMPLETED
    assert plan.progress > 0


if __name__ == "__main__":
    test_agent_basic_run()
    test_agent_with_planning()
    test_agent_tools_registered()
    test_memory_operations()
    test_working_memory()
    test_planner()
    test_plan_execution_tracking()
    print("All agent tests passed! ✅")
