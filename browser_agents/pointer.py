"""--pointer: where the mouse is and which button is held down.

A person sees this; the text page does not show it, so after mouse_move or
mouse_down the page often looks unchanged. It is worked out only from the
agent's own actions. Nothing is added to the page.
"""
from __future__ import annotations

import ast

BUTTONS = ("left", "middle", "right")


class Pointer:
    def __init__(self) -> None:
        self.where = ""
        self.held: list[str] = []

    def update(self, action: str | None, error: str = "") -> None:
        """Apply one executed action. After an error, the position is unknown."""
        try:
            call = ast.parse((action or "").strip(), mode="eval").body
            name = call.func.id
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        except (SyntaxError, ValueError, AttributeError):
            if error:
                self.where = "unknown"
            return
        if name in ("mouse_move", "mouse_down", "mouse_up", "mouse_click", "mouse_dblclick"):
            x = kwargs.get("x", args[0] if args else None)
            y = kwargs.get("y", args[1] if len(args) > 1 else None)
            button = kwargs.get("button", args[2] if len(args) > 2 else "left")
            if error or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                self.where = "unknown"
                return
            self.where = f"at ({x:g},{y:g})"
            if name == "mouse_down" and button in BUTTONS and button not in self.held:
                self.held.append(button)
            elif name != "mouse_down" and name != "mouse_move" and button in self.held:
                self.held.remove(button)
        elif name in ("click", "dblclick", "hover"):
            bid = kwargs.get("bid", args[0] if args else "?")
            self.where = "unknown" if error else f"over [{bid}]"
            if name != "hover" and not error and "left" in self.held:
                self.held.remove("left")

    def text(self) -> str:
        if not self.where:
            return "The mouse has not been moved yet and no button is held."
        place = "The mouse position is unknown" if self.where == "unknown" else f"The mouse is {self.where}"
        if not self.held:
            return f"{place} and no button is held."
        return f"{place} and the {' and '.join(self.held)} button is held down."
