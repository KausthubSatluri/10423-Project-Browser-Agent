from __future__ import annotations

from agentlab.llm import tracking
from agentlab.llm.llm_utils import AIMessage


class FakeChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.last = {}

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        text = self.responses.pop(0)
        self.last = {"n_retry_llm": 0, "api_latency_seconds": 0.01}
        if hasattr(tracking.TRACKER, "instance") and isinstance(
            tracking.TRACKER.instance, tracking.LLMTracker
        ):
            tracking.TRACKER.instance(10, 5, 0.001)
        return AIMessage(text)

    def get_stats(self):
        return dict(self.last)


def observation():
    return {
        "goal_object": [{"type": "text", "text": "Click Submit"}],
        "axtree_txt": "[b1] button 'Submit' visible clickable center=(10, 20)",
        "pruned_html": "",
        "last_action_error": "",
        "focused_element_bid": None,
        "open_pages_urls": ["file:///task.html"],
        "open_pages_titles": ["Task"],
        "active_page_index": 0,
        "chat_messages": [],
    }

