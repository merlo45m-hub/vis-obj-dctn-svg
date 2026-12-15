"""
Tool registry and definitions for the orchestrator.
"""

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class Tool:
    name: str
    description: str
    function: Callable[..., Awaitable[Any]]
    parameters: Dict[str, Any]  # JSON Schema
    category: str = "general"
    output_contract: Optional[Dict[str, Any]] = None
    adapter: str = "production"
    fake_allowed: bool = False


@dataclass
class ToolResult:
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _validate_arguments(tool: Tool, arguments: Dict[str, Any]) -> List[str]:
    """Check arguments against the tool JSON schema (required, unknown, type)."""
    schema = tool.parameters
    properties = schema.get("properties", {})
    errors: List[str] = []
    for key in schema.get("required", []):
        if key not in arguments:
            errors.append(f"Missing required parameter: {key}")
    for key in arguments:
        if key not in properties:
            errors.append(f"Unknown parameter: {key}")

    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    for key, value in arguments.items():
        expected = (properties.get(key) or {}).get("type")
        if expected not in type_map:
            continue
        if expected == "integer" and isinstance(value, bool):
            errors.append(f"Parameter {key} must be an integer")
            continue
        if expected == "number" and isinstance(value, bool):
            errors.append(f"Parameter {key} must be a number")
            continue
        if not isinstance(value, type_map[expected]):
            errors.append(f"Parameter {key} must be of type {expected}")
    return errors


def _validate_output(tool: Tool, result: ToolResult) -> Optional[str]:
    """Validate a successful tool result against its output contract."""
    contract = tool.output_contract
    if not contract or not result.success:
        return None
    kind = contract.get("kind")
    data = result.data
    validate = contract.get("validate", "")
    if kind == "json":
        if not isinstance(data, (dict, list)):
            return "JSON output is not an object or array"
        if "detections" in validate:
            if not isinstance(data, dict) or not isinstance(data.get("detections"), list):
                return "detections is not a list"
            if "count" in validate and data.get("count") != len(data.get("detections", [])):
                return "count does not match detections"
        if "entry_id" in validate and (not isinstance(data, dict) or not data.get("entry_id")):
            return "entry_id missing"
    elif kind == "svg":
        svg = data.get("svg") if isinstance(data, dict) else data
        if not isinstance(svg, str) or not svg.strip():
            return "SVG output is empty"
    elif kind == "mesh":
        path = data.get("output_path") if isinstance(data, dict) else None
        if not path:
            return "mesh output_path missing"
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            return "mesh artifact missing or empty"
    return None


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
            if not isinstance(arguments, dict):
                return ToolResult(False, error="Tool arguments must be an object")

            # Validate arguments against the tool schema
            validation_errors = _validate_arguments(tool, arguments)
            if validation_errors:
                return ToolResult(False, error="; ".join(validation_errors))

            # Execute the tool function
            if inspect.iscoroutinefunction(tool.function):
                result = await tool.function(**arguments)
            else:
                result = tool.function(**arguments)

            # Normalize result
            if isinstance(result, ToolResult):
                pass
            elif isinstance(result, dict):
                # Tools report their own status in the dict; honour it instead of
                # assuming every returned dict succeeded.
                if "success" in result:
                    result = ToolResult(
                        bool(result["success"]),
                        data=result,
                        error=None if result["success"] else (result.get("error") or "tool failed"),
                    )
                else:
                    result = ToolResult(True, data=result)
            else:
                result = ToolResult(True, data={"result": result})

            validation_error = _validate_output(tool, result)
            if validation_error:
                return ToolResult(False, data=result.data, error=validation_error)
            return result

        except Exception as e:
            logger.exception(f"Tool {name} execution failed")
            return ToolResult(False, error=str(e))

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())