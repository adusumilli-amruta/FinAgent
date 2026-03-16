"""
Dynamic tool registry with decorator-based registration.

Provides a clean interface for defining, registering, and invoking
agent tools with automatic schema generation for LLM consumption.
"""

import json
import inspect
from typing import Any, Callable, Optional
from dataclasses import dataclass, field


@dataclass
class ToolSchema:
    """Schema describing a registered tool for LLM consumption."""
    name: str
    description: str
    parameters: dict
    func: Callable
    examples: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to OpenAI-compatible tool schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """
    Registry for agent tools with automatic schema generation.

    Tools are registered using the `@tool` decorator or `register()`
    method. Each tool gets an auto-generated JSON schema describing
    its parameters for LLM consumption.

    Example:
        >>> registry = ToolRegistry()
        >>> @registry.register_tool(description="Add two numbers")
        ... def add(a: float, b: float) -> float:
        ...     return a + b
        >>> result = registry.invoke("add", {"a": 1, "b": 2})
        >>> print(result)  # 3.0
    """

    def __init__(self):
        self._tools: dict[str, ToolSchema] = {}

    def register_tool(
        self,
        description: str = "",
        name: Optional[str] = None,
        examples: Optional[list[dict]] = None,
    ) -> Callable:
        """
        Decorator to register a function as an agent tool.

        Args:
            description: Human-readable tool description.
            name: Override tool name (defaults to function name).
            examples: Example invocations for few-shot prompting.
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            params = self._extract_parameters(func)

            schema = ToolSchema(
                name=tool_name,
                description=description or (func.__doc__ or "").strip(),
                parameters=params,
                func=func,
                examples=examples or [],
            )

            self._tools[tool_name] = schema
            return func

        return decorator

    def register(
        self,
        func: Callable,
        description: str = "",
        name: Optional[str] = None,
    ) -> None:
        """Register a tool function directly (non-decorator style)."""
        tool_name = name or func.__name__
        params = self._extract_parameters(func)

        self._tools[tool_name] = ToolSchema(
            name=tool_name,
            description=description or (func.__doc__ or "").strip(),
            parameters=params,
            func=func,
        )

    def invoke(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """
        Invoke a registered tool by name with given arguments.

        Args:
            tool_name: Name of the tool to invoke.
            arguments: Dictionary of arguments to pass.

        Returns:
            Tool execution result.

        Raises:
            KeyError: If tool is not registered.
            TypeError: If arguments don't match expected parameters.
        """
        if tool_name not in self._tools:
            available = ", ".join(self._tools.keys())
            raise KeyError(
                f"Tool '{tool_name}' not found. Available: {available}"
            )

        schema = self._tools[tool_name]

        try:
            result = schema.func(**arguments)
            return result
        except TypeError as e:
            raise TypeError(
                f"Invalid arguments for tool '{tool_name}': {e}\n"
                f"Expected: {schema.parameters}"
            ) from e

    def get_tool_schemas(self) -> list[dict]:
        """Return all tool schemas in LLM-compatible format."""
        return [schema.to_dict() for schema in self._tools.values()]

    def get_tool_descriptions(self) -> str:
        """Format all tool descriptions as a prompt-friendly string."""
        lines = []
        for schema in self._tools.values():
            params_str = json.dumps(schema.parameters, indent=2)
            lines.append(
                f"Tool: {schema.name}\n"
                f"Description: {schema.description}\n"
                f"Parameters: {params_str}\n"
            )
        return "\n---\n".join(lines)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    # ---- schema extraction ------------------------------------------------

    @staticmethod
    def _extract_parameters(func: Callable) -> dict:
        """Extract JSON-schema-style parameters from function signature."""
        sig = inspect.signature(func)
        hints = func.__annotations__

        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            prop: dict[str, Any] = {}
            annotation = hints.get(param_name, Any)

            # Map Python types to JSON schema types
            type_map = {
                str: "string",
                int: "integer",
                float: "number",
                bool: "boolean",
                list: "array",
                dict: "object",
            }

            if annotation in type_map:
                prop["type"] = type_map[annotation]
            elif hasattr(annotation, "__origin__"):
                origin = getattr(annotation, "__origin__", None)
                if origin is list:
                    prop["type"] = "array"
                elif origin is dict:
                    prop["type"] = "object"
                else:
                    prop["type"] = "string"
            else:
                prop["type"] = "string"

            if param.default is inspect.Parameter.empty:
                required.append(param_name)
            else:
                prop["default"] = param.default

            properties[param_name] = prop

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }


# ---------------------------------------------------------------------------
# Convenience decorator for standalone use
# ---------------------------------------------------------------------------
_global_registry = ToolRegistry()


def tool(
    description: str = "", name: Optional[str] = None
) -> Callable:
    """Global tool registration decorator."""
    return _global_registry.register_tool(description=description, name=name)
