from __future__ import annotations

import re

import tiktoken


INTERACTIVE_ROLES = {
    "button",
    "checkbox",
    "combobox",
    "link",
    "listbox",
    "menuitem",
    "option",
    "radio",
    "searchbox",
    "slider",
    "spinbutton",
    "switch",
    "tab",
    "textbox",
    "treeitem",
}
_ROLE_RE = re.compile(r"\b(" + "|".join(sorted(INTERACTIVE_ROLES)) + r")\b", re.I)
_CONTEXT_RE = re.compile(r"\b(label|legend|heading|StaticText|text)\b", re.I)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def filter_interactive_axtree(axtree: str) -> str:
    """Deterministically retain visible actionable nodes and label context.

    The input must already have been flattened with BrowserGym's
    ``filter_visible_only=True``. The reducer preserves actionable lines,
    ancestors needed to understand nesting, their direct text descendants, and
    adjacent label-like siblings. Existing BrowserGym bids are never rewritten.
    """
    lines = axtree.splitlines()
    if not lines:
        return axtree

    actionable = {
        i
        for i, line in enumerate(lines)
        if _ROLE_RE.search(line) or "clickable" in line.lower()
    }
    keep = set(actionable)

    for index in actionable:
        current_indent = _indent(lines[index])

        # Preserve all ancestors, which carry group/form names.
        wanted_indent = current_indent
        for parent in range(index - 1, -1, -1):
            parent_indent = _indent(lines[parent])
            if parent_indent < wanted_indent:
                keep.add(parent)
                wanted_indent = parent_indent
                if wanted_indent == 0:
                    break

        # Preserve direct textual descendants (accessible names/descriptions).
        for child in range(index + 1, len(lines)):
            child_indent = _indent(lines[child])
            if child_indent <= current_indent:
                break
            if _CONTEXT_RE.search(lines[child]):
                keep.add(child)

        # Preserve nearby sibling labels. Stop at another actionable control.
        for direction in (-1, 1):
            cursor = index + direction
            while 0 <= cursor < len(lines) and abs(cursor - index) <= 2:
                other_indent = _indent(lines[cursor])
                if other_indent < current_indent:
                    break
                if other_indent == current_indent and _CONTEXT_RE.search(lines[cursor]):
                    keep.add(cursor)
                if cursor in actionable:
                    break
                cursor += direction

    return "\n".join(line for i, line in enumerate(lines) if i in keep)


def prompt_reduction(original: str, reduced: str) -> dict[str, float | int]:
    original_chars = len(original)
    reduced_chars = len(reduced)
    encoding = tiktoken.get_encoding("cl100k_base")
    original_tokens = len(encoding.encode(original))
    reduced_tokens = len(encoding.encode(reduced))
    return {
        "observation_chars_before": original_chars,
        "observation_chars_after": reduced_chars,
        "observation_char_reduction_fraction": (
            0.0 if original_chars == 0 else 1 - reduced_chars / original_chars
        ),
        "observation_tokens_before_estimated": original_tokens,
        "observation_tokens_after_estimated": reduced_tokens,
        "observation_token_reduction_fraction_estimated": (
            0.0 if original_tokens == 0 else 1 - reduced_tokens / original_tokens
        ),
    }

