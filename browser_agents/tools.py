"""Native DeepSeek tool calling for the `native_tools` condition.

The tool list is generated from BrowserGym's own action functions, so it always
matches the action set the browser executes. A returned tool call is converted
back into the same action string GenericAgent would have produced and passes
through the same validation.
"""
from __future__ import annotations

import inspect
import json
import types
import typing
from typing import Any

import browsergym.core.action.functions as browsergym_functions

from .actions import validate_action


NATIVE_TOOLS_SYSTEM_SUFFIX = (
    "\n\nBefore each action, write one or two sentences about what you see on the "
    "page and why you are choosing your next action. Then call exactly one tool."
)

NATIVE_TOOLS_ACTION_NOTE = (
    "Each action below is available as a tool with the same name and arguments. "
    "Call it as a tool; do not write it as text.\n\n"
)


def _action_function(name: str):
    func = getattr(browsergym_functions, name, None)
    if func is None:
        raise ValueError(f"Unknown action '{name}'")
    return func


def _json_schema(annotation: Any) -> dict[str, Any]:
    """Map a BrowserGym parameter annotation to a JSON schema."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if origin is typing.Literal:
        return {"type": "string", "enum": list(args)}
    if origin is list:
        return {"type": "array", "items": _json_schema(args[0]) if args else {}}
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [_json_schema(arg) for arg in args]}
    raise ValueError(f"Unsupported action parameter type: {annotation!r}")


def build_tools(action_set) -> list[dict[str, Any]]:
    """Return OpenAI/DeepSeek-format tool definitions for every allowed action."""
    tools = []
    for name, action in action_set.action_set.items():
        func = _action_function(name)
        hints = typing.get_type_hints(func)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in inspect.signature(func).parameters.values():
            schema = _json_schema(hints[param.name])
            if param.default is not inspect.Parameter.empty:
                schema["default"] = param.default
            else:
                required.append(param.name)
            properties[param.name] = schema
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": action.description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
        )
    return tools


def tool_call_to_action(
    name: str, arguments: str | dict, action_set, *, coordinate_mode: bool = False
) -> str:
    """Convert one tool call into a validated BrowserGym action string.

    Required parameters are passed positionally and optional ones by keyword, so
    skipping an optional parameter can never shift the meaning of later ones.
    Raises ValueError with a model-readable message if the call is invalid.
    """
    if name not in action_set.action_set:
        raise ValueError(f"'{name}' is not an available action.")
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Tool arguments for '{name}' are not valid JSON: {exc.msg}") from exc
    else:
        args = dict(arguments or {})
    if not isinstance(args, dict):
        raise ValueError(f"Tool arguments for '{name}' must be a JSON object.")

    params = inspect.signature(_action_function(name)).parameters
    unknown = sorted(set(args) - set(params))
    if unknown:
        raise ValueError(f"Unknown arguments for '{name}': {unknown}")
    parts = []
    for param in params.values():
        required = param.default is inspect.Parameter.empty
        if required and param.name not in args:
            raise ValueError(f"Missing required argument '{param.name}' for '{name}'.")
        if param.name not in args:
            continue
        value = repr(args[param.name])
        parts.append(value if required else f"{param.name}={value}")
    action = f"{name}({', '.join(parts)})"
    try:
        validate_action(action, action_set, coordinate_mode=coordinate_mode)
    except Exception as exc:  # BrowserGym raises several exception types
        raise ValueError(f"Invalid action {action}: {exc}") from exc
    return action


def describe_tool_calls(tool_calls: list[Any]) -> str:
    """Readable text for logging/retry history, e.g. `[tool call] fill({...})`."""
    lines = []
    for call in tool_calls:
        lines.append(f"[tool call] {call.function.name}({call.function.arguments})")
    return "\n".join(lines)
