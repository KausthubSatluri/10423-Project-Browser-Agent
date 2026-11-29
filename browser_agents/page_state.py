"""--page-state: page details a person can see but the HTML and AXTree leave out.

Reads the selected text and how far each scrollable area is scrolled. It only
reads the page; it never changes it, and it uses no task-specific information.
Only the main frame is read.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import playwright.sync_api
from browsergym.core.constants import BROWSERGYM_ID_ATTRIBUTE

logger = logging.getLogger(__name__)

MAX_SELECTED_CHARS = 500
MAX_SCROLL_AREAS = 10

READ_PAGE_STATE_JS = """\
(bidAttr) => {
    // Text selected inside an input or textarea is not part of getSelection().
    let selected = "";
    const active = document.activeElement;
    if (active && (active.tagName === "TEXTAREA" || active.tagName === "INPUT")) {
        if (active.type !== "password" && typeof active.selectionStart === "number") {
            selected = active.value.substring(active.selectionStart, active.selectionEnd);
        }
    }
    if (!selected) {
        selected = String(window.getSelection() || "");
    }

    const areas = [];
    const add = (name, el) => {
        const max = el.scrollHeight - el.clientHeight;
        if (max > 1) areas.push({name: name, top: el.scrollTop, max: max});
    };
    const root = document.scrollingElement;
    if (root && getComputedStyle(root).overflowY !== "hidden") add("page", root);
    for (const el of document.querySelectorAll("[" + bidAttr + "]")) {
        if (el === root || el === document.body || el === document.documentElement) continue;
        if (el.clientHeight === 0 || el.getClientRects().length === 0) continue;
        const style = getComputedStyle(el);
        if (style.visibility === "hidden") continue;
        if (style.overflowY !== "auto" && style.overflowY !== "scroll") continue;
        add("[" + el.getAttribute(bidAttr) + "] " + el.tagName.toLowerCase(), el);
    }
    return {selected: selected, areas: areas};
}"""


def format_page_state(state: dict[str, Any]) -> str:
    """Render the state as the short lines shown to the model."""
    selected = state["selected"]
    if not selected.strip():
        lines = ["Selected text: none"]
    else:
        shown = selected[:MAX_SELECTED_CHARS]
        more = " (cut short)" if len(selected) > MAX_SELECTED_CHARS else ""
        lines = [f"Selected text: {json.dumps(shown, ensure_ascii=False)}{more}"]
    for area in state["areas"][:MAX_SCROLL_AREAS]:
        top, maximum = area["top"], area["max"]
        # Browsers can stop a fraction of a pixel short of either end.
        if top <= 1:
            where = "at the top (0%)"
        elif top >= maximum - 1:
            where = "at the bottom (100%)"
        else:
            where = f"{min(99, max(1, round(100 * top / maximum)))}% of the way down"
        lines.append(f"Scroll position of {area['name']}: {where}")
    return "\n".join(lines)


def read_page_state(page: playwright.sync_api.Page) -> str:
    """Return the page state text, or "" if the page cannot be read right now."""
    try:
        return format_page_state(page.evaluate(READ_PAGE_STATE_JS, BROWSERGYM_ID_ATTRIBUTE))
    except playwright.sync_api.Error as exc:
        logger.warning("Could not read the page state: %s", exc)
        return ""
