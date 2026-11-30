from __future__ import annotations

import ast
from dataclasses import dataclass

from bgym import HighLevelActionSetArgs


COORDINATE_ACTIONS = {
    "scroll",
    "scroll_at",
    "mouse_move",
    "mouse_up",
    "mouse_down",
    "mouse_click",
    "mouse_dblclick",
    "mouse_drag_and_drop",
    "mouse_upload_file",
    "keyboard_down",
    "keyboard_up",
    "keyboard_press",
    "keyboard_type",
    "keyboard_insert_text",
    "noop",
}
COORDINATE_PREFIX_COUNTS = {
    "scroll_at": 2,
    "mouse_move": 2,
    "mouse_up": 2,
    "mouse_down": 2,
    "mouse_click": 2,
    "mouse_dblclick": 2,
    "mouse_drag_and_drop": 4,
    "mouse_upload_file": 2,
}

# The only actions in BrowserGym's miniwob_all set that target elements by bid.
MINIWOB_BID_ACTIONS = ("click", "fill")


@dataclass
class CoordinateMiniwobActionSetArgs(HighLevelActionSetArgs):
    """An official action set without its bid actions.

    Used for coordinates on the leaderboard baseline. BrowserGym's ``coord``
    subset would also add actions the leaderboard agent does not have (such as
    ``mouse_drag_and_drop``), which would change more than the grounding.
    """

    def make_action_set(self):
        action_set = super().make_action_set()
        for name in MINIWOB_BID_ACTIONS:
            action_set.action_set.pop(name, None)
        return action_set


def parse_single_action(action: str) -> ast.Call:
    try:
        tree = ast.parse(action.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid action syntax: {exc.msg}") from exc
    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
        raise ValueError("Action must be one direct function call")
    return tree.body


def validate_coordinate_action(action: str) -> str:
    call = parse_single_action(action)
    name = call.func.id
    if name not in COORDINATE_ACTIONS:
        raise ValueError(f"{name} is not in the coordinate action interface")
    required = COORDINATE_PREFIX_COUNTS.get(name, 0)
    if len(call.args) < required:
        raise ValueError(f"{name} requires at least {required} coordinate arguments")
    for node in call.args[:required]:
        if not isinstance(node, ast.Constant) or not isinstance(node.value, (int, float)):
            raise ValueError("Coordinates must be literal numbers from the observation")
    return action


def validate_action(action: str, action_set, *, coordinate_mode: bool = False) -> str:
    if coordinate_mode:
        validate_coordinate_action(action)
    action_set.to_python_code(action)
    return action

