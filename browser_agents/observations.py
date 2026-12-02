from __future__ import annotations

import re

import tiktoken
from bs4 import BeautifulSoup, NavigableString, Tag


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
_QUOTED_RE = re.compile(r"'(?:[^'\\]|\\.)*'")
_NODE_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(\w+)")
# Node roles that carry text a person would read as a label or name for a control.
CONTEXT_ROLES = {"label", "labeltext", "legend", "heading", "statictext", "text"}


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _role(line: str) -> str:
    """The node's role: the first word after the optional ``[bid]``."""
    match = _NODE_RE.match(line)
    return match.group(1).lower() if match else ""


def _is_actionable(line: str) -> bool:
    # Look only outside quoted names/values, so page text such as
    # StaticText 'Click the button' is not mistaken for a control.
    unquoted = _QUOTED_RE.sub("''", line)
    return _role(line) in INTERACTIVE_ROLES or re.search(r"\bclickable\b", unquoted) is not None


def _subtree_end(lines: list[str], index: int) -> int:
    """Index one past the last descendant of ``lines[index]``."""
    base = _indent(lines[index])
    end = index + 1
    while end < len(lines) and _indent(lines[end]) > base:
        end += 1
    return end


def _keep_text_subtree(lines: list[str], index: int, keep: set[int]) -> None:
    keep.add(index)
    for child in range(index + 1, _subtree_end(lines, index)):
        if _role(lines[child]) in CONTEXT_ROLES:
            keep.add(child)


def filter_interactive_axtree(axtree: str) -> str:
    """Deterministically retain visible actionable nodes and label context.

    The input must already have been flattened with BrowserGym's
    ``filter_visible_only=True``. The reducer preserves actionable lines,
    ancestors needed to understand nesting, their direct text descendants, and
    the nearest label-like sibling on each side (with that sibling's text).
    Existing BrowserGym bids are never rewritten. If the page has no
    actionable node at all, the input is returned unchanged rather than an
    empty observation.
    """
    lines = axtree.splitlines()
    if not lines:
        return axtree

    actionable = {i for i, line in enumerate(lines) if _is_actionable(line)}
    if not actionable:
        return axtree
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
        for child in range(index + 1, _subtree_end(lines, index)):
            if _role(lines[child]) in CONTEXT_ROLES:
                keep.add(child)

        # Preserve the nearest sibling on each side if it is label-like,
        # together with its text. Siblings are counted as nodes, not lines,
        # so a LabelText whose StaticText sits on deeper lines still counts.
        previous = None
        for cursor in range(index - 1, -1, -1):
            indent = _indent(lines[cursor])
            if indent < current_indent:
                break
            if indent == current_indent:
                previous = cursor
                break
        following = _subtree_end(lines, index)
        if following >= len(lines) or _indent(lines[following]) != current_indent:
            following = None
        for sibling in (previous, following):
            if sibling is None or sibling in actionable:
                continue
            if _role(lines[sibling]) in CONTEXT_ROLES:
                _keep_text_subtree(lines, sibling, keep)

    return "\n".join(line for i, line in enumerate(lines) if i in keep)


INTERACTIVE_TAGS = {"a", "button", "input", "option", "select", "textarea"}
CONTEXT_TAGS = {"label", "legend", "h1", "h2", "h3", "h4", "h5", "h6"}


def _is_actionable_tag(tag: Tag) -> bool:
    # BrowserGym writes ``clickable`` as an attribute in the HTML.
    return (
        tag.name in INTERACTIVE_TAGS
        or tag.has_attr("clickable")
        or str(tag.get("role", "")).lower() in INTERACTIVE_ROLES
    )


def _html_sibling(node: Tag, forward: bool):
    """The nearest sibling on one side, ignoring whitespace between tags."""
    for sibling in node.next_siblings if forward else node.previous_siblings:
        if isinstance(sibling, Tag) or str(sibling).strip():
            return sibling
    return None


def filter_interactive_html(html: str) -> str:
    """HTML counterpart of ``filter_interactive_axtree``.

    The leaderboard prompt shows the page as both HTML and AXTree, so reducing
    only the AXTree would leave all the removed text in the HTML. Keeps
    actionable elements with their text, their ancestors' tags (not the
    ancestors' other text), and the nearest label-like sibling or text on each
    side. Attributes and bids are never rewritten. A page with no actionable
    element is returned unchanged.
    """
    soup = BeautifulSoup(html, "html.parser")
    actionable = [tag for tag in soup.find_all(True) if _is_actionable_tag(tag)]
    if not actionable:
        return html

    # Compare nodes by identity: BeautifulSoup treats equal-looking nodes as equal.
    keep: set[int] = set()
    for tag in actionable:
        keep.add(id(tag))
        keep.update(id(parent) for parent in tag.parents)
        for node in tag.descendants:
            if isinstance(node, NavigableString) and node.strip():
                keep.add(id(node))
                for parent in node.parents:
                    if parent is tag:
                        break
                    keep.add(id(parent))
        for forward in (False, True):
            sibling = _html_sibling(tag, forward)
            if isinstance(sibling, NavigableString):
                keep.add(id(sibling))
            elif (
                sibling is not None
                and sibling.name in CONTEXT_TAGS
                and not _is_actionable_tag(sibling)
            ):
                keep.add(id(sibling))
                keep.update(id(node) for node in sibling.descendants)

    for node in list(soup.descendants):
        if id(node) not in keep:
            node.extract()
    return soup.prettify()


_NAME_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?\w+\s+'((?:[^'\\]|\\.)*)'")
_HAS_BID_RE = re.compile(r"^\s*\[[^\]]*\]")
# Roles that only restate text already on their parent line.
_REDUNDANT_ROLES = {"inlinetextbox", "linebreak"}


def _name(line: str) -> str | None:
    match = _NAME_RE.match(line)
    return match.group(1) if match else None


def clean_axtree(axtree: str) -> str:
    """Remove redundant AXTree lines without removing any information.

    Used by the ``clean_page`` variant. Every node that has a bid is kept, and
    so is every StaticText with text of its own. Dropped lines are only:

    * ``InlineTextBox`` and ``LineBreak`` nodes, which repeat their parent's
      text split at layout line breaks;
    * ``StaticText`` (without a bid) with an empty name;
    * ``StaticText`` (without a bid) whose text equals its parent's name,
      e.g. the ``StaticText 'Submit'`` under ``button 'Submit'``.
    """
    kept: list[str] = []
    # Stack of (indent, name) for the ancestors of the current line.
    stack: list[tuple[int, str | None]] = []
    for line in axtree.splitlines():
        indent = _indent(line)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        role = _role(line)
        name = _name(line)
        drop = False
        if not _HAS_BID_RE.match(line):
            if role in _REDUNDANT_ROLES:
                drop = True
            elif role == "statictext" and name is not None:
                parent = stack[-1][1] if stack else None
                drop = not name.strip() or (
                    parent is not None and parent.strip() == name.strip()
                )
        stack.append((indent, name))
        if not drop:
            kept.append(line)
    return "\n".join(kept)


_HTML_SPACE = " \t\r\n\f"
# Spacing inside these elements is part of the content.
_KEEP_SPACING_TAGS = {"pre", "textarea"}


def _keeps_spacing(node) -> bool:
    return getattr(node, "name", None) in _KEEP_SPACING_TAGS or any(
        parent.name in _KEEP_SPACING_TAGS for parent in node.parents
    )


def clean_html(html: str, axtree: str) -> str:
    """HTML counterpart of ``clean_axtree``: the same content with less spacing.

    Only two things are removed:

    * indentation and line breaks around tags and text, except inside ``pre``
      and ``textarea``. Siblings stay on separate lines, so separate texts are
      never joined;
    * a ``head`` that holds nothing but the page title, when the AXTree's root
      line shows the same title.

    All other elements (including empty ones, such as blocks to count, and ones
    that aren't visible), text, attributes and bids are kept.
    """
    soup = BeautifulSoup(html, "html.parser")
    lines = axtree.lstrip().splitlines()
    title = _name(lines[0]) if lines and _role(lines[0]) == "rootwebarea" else None
    for head in soup.find_all("head"):
        if (
            title
            and [tag.name for tag in head.find_all(True)] == ["title"]
            and head.get_text().strip() == title.strip()
        ):
            head.decompose()

    for node in soup.find_all(string=True):
        # Comments and other special strings are subclasses; leave them alone.
        if type(node) is not NavigableString or _keeps_spacing(node):
            continue
        text = node.strip(_HTML_SPACE)
        if text:
            node.replace_with(NavigableString(text))
        else:
            node.extract()

    for tag in [soup, *soup.find_all(True)]:
        children = list(tag.children)
        if _keeps_spacing(tag) or not any(isinstance(child, Tag) for child in children):
            continue
        for child in children:
            child.insert_before(NavigableString("\n"))
        children[-1].insert_after(NavigableString("\n"))
    return str(soup).strip(_HTML_SPACE)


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

