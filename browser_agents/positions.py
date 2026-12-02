"""--positions: where things are on the page, in the units the mouse_* actions use.

The action list already has mouse actions with x, y, but the text page never
says where anything is. This adds each element's box (AgentLab's own option)
and a short guide. "shapes" also lists the shapes inside SVGs, which have no
bid and so no box. It only reads the page and uses no task-specific information.
Only the main frame is read.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import playwright.sync_api

logger = logging.getLogger(__name__)

MAX_SHAPES = 60

READ_POSITIONS_JS = """\
() => {
    const TAGS = "circle,ellipse,rect,line,polyline,polygon,path,text,image";
    const ATTRS = ["id", "class", "fill", "stroke"];
    const shapes = [];
    for (const svg of document.querySelectorAll("svg")) {
        const outer = svg.getBoundingClientRect();
        // Small SVGs are icons; the element around them already has a box.
        if (outer.width < 32 && outer.height < 32) continue;
        for (const el of svg.querySelectorAll(TAGS)) {
            if (el.closest("svg") !== svg || el.closest("defs,clipPath,mask,pattern,marker")) continue;
            const style = getComputedStyle(el);
            const r = el.getBoundingClientRect();
            if (style.display === "none" || style.visibility === "hidden") continue;
            if (r.width === 0 && r.height === 0) continue;
            const m = el.getScreenCTM();
            const at = (x, y) => m && [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f];
            let points = null;
            if (el.tagName === "line") {
                points = [at(el.x1.baseVal.value, el.y1.baseVal.value),
                          at(el.x2.baseVal.value, el.y2.baseVal.value)];
            } else if (el.tagName === "polygon" || el.tagName === "polyline") {
                points = Array.from(el.points).slice(0, 12).map(p => at(p.x, p.y));
            }
            const attrs = {};
            for (const name of ATTRS) {
                const value = el.getAttribute(name);
                if (value) attrs[name] = value.slice(0, 40);
            }
            shapes.push({
                tag: el.tagName, attrs: attrs,
                text: el.tagName === "text" ? el.textContent.trim().slice(0, 40) : "",
                box: [r.left, r.top, r.right, r.bottom],
                points: m ? points : null,
            });
        }
    }
    return {width: innerWidth, height: innerHeight, shapes: shapes};
}"""


def _xy(x: float, y: float, scale: float) -> str:
    return f"({round(x * scale)},{round(y * scale)})"


def _shape_line(shape: dict[str, Any], scale: float) -> str:
    left, top, right, bottom = shape["box"]
    parts = [shape["tag"]]
    if shape["text"]:
        parts.append(json.dumps(shape["text"], ensure_ascii=False))
    parts += [f'{name}="{value}"' for name, value in shape["attrs"].items()]
    parts.append(f"center={_xy((left + right) / 2, (top + bottom) / 2, scale)}")
    parts.append("box=(" + ",".join(str(round(v * scale)) for v in shape["box"]) + ")")
    if shape["points"]:
        parts.append("points=" + " ".join(_xy(x, y, scale) for x, y in shape["points"]))
    return "- " + " ".join(parts)


def format_positions(state: dict[str, Any], scale: float, mode: str) -> str:
    """Render the guide (and, for "shapes", the shape list) shown to the model."""
    width, height = round(state["width"] * scale), round(state["height"] * scale)
    lines = [
        'box="(left,top,right,bottom)" is where an element is, in the same units as the '
        "x, y of the mouse_* actions.",
        f"The visible area is x 0 to {width}, y 0 to {height}. mouse_* actions cannot reach "
        "anything outside it until you scroll.",
        "When an element has a bid, prefer bid actions such as click and fill. Use mouse_* "
        "actions for exact positions, dragging, or things without a bid.",
    ]
    if mode == "boxes":
        lines.append(
            "Numbers inside an SVG (x, y, cx, cy, points) are not mouse positions. If the SVG "
            f"has no viewBox or transform, multiply them by {scale:g} and add the SVG's left "
            "and top."
        )
        return "\n".join(lines)
    shapes = state["shapes"]
    if shapes:
        lines.append(
            "Numbers inside an SVG (x, y, cx, cy, points) are not mouse positions. These are "
            "the mouse positions of its shapes, in page order:"
        )
        lines += [_shape_line(shape, scale) for shape in shapes[:MAX_SHAPES]]
        if len(shapes) > MAX_SHAPES:
            lines.append(f"({len(shapes) - MAX_SHAPES} more shapes not shown)")
    return "\n".join(lines)


def read_positions(page: playwright.sync_api.Page, mode: str) -> str:
    """Return the positions text, or "" if the page cannot be read right now."""
    try:
        state = page.evaluate(READ_POSITIONS_JS)
    except playwright.sync_api.Error as exc:
        logger.warning("Could not read the positions: %s", exc)
        return ""
    return format_positions(state, getattr(page, "_bgym_scale_factor", 1.0), mode)
