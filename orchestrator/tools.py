"""
Tool registry and definitions for the orchestrator.
"""

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    function: Callable[..., Awaitable[Any]]
    parameters: Dict[str, Any]  # JSON Schema
    category: str = "general"


@dataclass
class ToolResult:
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """Registry for managing and executing tools."""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> bool:
        """Unregister a tool."""
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get OpenAI-compatible tool schemas for LLM function calling."""
        schemas = []
        for tool in self._tools.values():
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            })
        return schemas

    async def execute(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        """Execute a tool by name with arguments."""
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(False, error=f"Tool not found: {name}")

        try:
            # Validate required parameters
            required = tool.parameters.get("required", [])
            for req in required:
                if req not in arguments:
                    return ToolResult(False, error=f"Missing required parameter: {req}")

            # Execute the tool function
            if inspect.iscoroutinefunction(tool.function):
                result = await tool.function(**arguments)
            else:
                result = tool.function(**arguments)

            # Normalize result
            if isinstance(result, ToolResult):
                return result
            elif isinstance(result, dict):
                # Tools report their own status in the dict; honour it instead of
                # assuming every returned dict succeeded.
                if "success" in result:
                    return ToolResult(
                        bool(result["success"]),
                        data=result,
                        error=result.get("error"),
                    )
                return ToolResult(True, data=result)
            else:
                return ToolResult(True, data={"result": result})

        except Exception as e:
            logger.exception(f"Tool {name} execution failed")
            return ToolResult(False, error=str(e))

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())