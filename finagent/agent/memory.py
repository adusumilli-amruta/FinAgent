"""
Agent memory system with short-term, long-term, and working memory.

Implements a three-tier memory architecture for maintaining context
across multi-step reasoning and long-horizon tasks.
"""

from dataclasses import dataclass, field
from typing import Any, Optional
from collections import deque

import numpy as np


@dataclass
class MemoryEntry:
    """A single memory entry with content and metadata."""
    content: str
    entry_type: str  # "observation", "thought", "action", "result"
    step: int
    metadata: dict = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        preview = self.content[:60].replace("\n", " ")
        return f"MemoryEntry(type={self.entry_type}, step={self.step}, '{preview}...')"


class AgentMemory:
    """
    Three-tier memory system for the financial agent.

    - **Short-term memory**: Recent conversation turns (sliding window)
    - **Long-term memory**: Persistent episodic store with similarity retrieval
    - **Working memory**: Current task state and intermediate results

    Args:
        short_term_window: Number of recent entries to keep in STM.
        long_term_capacity: Maximum entries in long-term store.
    """

    def __init__(
        self,
        short_term_window: int = 10,
        long_term_capacity: int = 1000,
    ):
        self.short_term_window = short_term_window
        self.long_term_capacity = long_term_capacity

        # Short-term: recent conversation turns
        self._short_term: deque[MemoryEntry] = deque(maxlen=short_term_window)

        # Long-term: episodic memory with retrieval
        self._long_term: list[MemoryEntry] = []
        self._lt_embeddings: list[np.ndarray] = []

        # Working memory: current reasoning state
        self._working: dict[str, Any] = {
            "current_plan": None,
            "completed_steps": [],
            "intermediate_results": {},
            "context": {},
        }

    def add_short_term(
        self,
        content: str,
        entry_type: str,
        step: int,
        metadata: Optional[dict] = None,
    ) -> None:
        """Add an entry to short-term memory."""
        entry = MemoryEntry(
            content=content,
            entry_type=entry_type,
            step=step,
            metadata=metadata or {},
        )
        self._short_term.append(entry)

    def add_long_term(
        self,
        content: str,
        entry_type: str,
        step: int,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Add an entry to long-term episodic memory.

        Evicts oldest entries if capacity is exceeded.
        """
        entry = MemoryEntry(
            content=content,
            entry_type=entry_type,
            step=step,
            metadata=metadata or {},
            embedding=embedding,
        )

        if len(self._long_term) >= self.long_term_capacity:
            self._long_term.pop(0)
            if self._lt_embeddings:
                self._lt_embeddings.pop(0)

        self._long_term.append(entry)
        if embedding is not None:
            self._lt_embeddings.append(embedding)

    def retrieve_long_term(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[MemoryEntry]:
        """
        Retrieve similar entries from long-term memory.

        Uses cosine similarity between query and stored embeddings.
        """
        if not self._lt_embeddings:
            return self._long_term[:top_k]

        emb_matrix = np.array(self._lt_embeddings)
        scores = emb_matrix @ query_embedding
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [self._long_term[i] for i in top_indices if i < len(self._long_term)]

    def get_short_term_context(self) -> str:
        """Format short-term memory as context string."""
        if not self._short_term:
            return "No previous context."

        lines = []
        for entry in self._short_term:
            lines.append(f"[Step {entry.step} - {entry.entry_type}] {entry.content}")
        return "\n".join(lines)

    def set_working(self, key: str, value: Any) -> None:
        """Update working memory state."""
        self._working[key] = value

    def get_working(self, key: str, default: Any = None) -> Any:
        """Retrieve from working memory."""
        return self._working.get(key, default)

    def add_intermediate_result(self, key: str, result: Any) -> None:
        """Store an intermediate result in working memory."""
        self._working["intermediate_results"][key] = result

    def mark_step_complete(self, step_description: str) -> None:
        """Record a completed reasoning step."""
        self._working["completed_steps"].append(step_description)

    def clear_working(self) -> None:
        """Reset working memory for a new task."""
        self._working = {
            "current_plan": None,
            "completed_steps": [],
            "intermediate_results": {},
            "context": {},
        }

    def get_stats(self) -> dict:
        """Return memory system statistics."""
        return {
            "short_term_entries": len(self._short_term),
            "long_term_entries": len(self._long_term),
            "working_memory_keys": list(self._working.keys()),
            "completed_steps": len(self._working["completed_steps"]),
        }

    def __repr__(self) -> str:
        return (
            f"AgentMemory(stm={len(self._short_term)}/{self.short_term_window}, "
            f"ltm={len(self._long_term)}/{self.long_term_capacity})"
        )
