import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agentlab.llm import tracking
from bgym import HighLevelActionSetArgs

from browser_agents.agent import DeepSeekGenericAgent, make_prompt_flags
from browser_agents.config import load_experiment_config
from browser_agents.deepseek_backend import DeepSeekChatModel
from browser_agents.tools import build_tools, tool_call_to_action

from .helpers import observation


def bid_action_set():
    return HighLevelActionSetArgs(
        subsets=("bid",), multiaction=False, strict=False, retry_with_force=True, demo_mode="off"
    ).make_action_set()


def call(name, arguments):
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


class FakeToolModel:
    """Returns scripted (content, [tool calls]) replies to call_with_tools."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def call_with_tools(self, messages, tools):
        self.calls.append((messages, tools))
        content, tool_calls = self.replies.pop(0)
        if hasattr(tracking.TRACKER, "instance") and isinstance(
            tracking.TRACKER.instance, tracking.LLMTracker
        ):
            tracking.TRACKER.instance(10, 5, 0.001)
        return {"content": content, "tool_calls": tool_calls}

    def get_stats(self):
        return {"n_retry_llm": 0}


def make_native_agent(replies, combined=None):
    config = load_experiment_config(
        "native_tools", combined=combined, env_file=None
    )
    fake = FakeToolModel(replies)
    with patch(
        "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model", return_value=fake
    ):
        agent = DeepSeekGenericAgent(config, make_prompt_flags(config))
    return agent, fake


class ToolSchemaTests(unittest.TestCase):
    def test_one_tool_per_action_with_types(self):
        tools = {t["function"]["name"]: t["function"] for t in build_tools(bid_action_set())}
        self.assertEqual(len(tools), 12)
        fill = tools["fill"]["parameters"]
        self.assertEqual(fill["required"], ["bid", "value"])
        self.assertEqual(fill["properties"]["enable_autocomplete_menu"]["type"], "boolean")
        click = tools["click"]["parameters"]["properties"]
        self.assertEqual(click["button"]["enum"], ["left", "middle", "right"])
        self.assertEqual(click["modifiers"]["type"], "array")
        self.assertIn("anyOf", tools["select_option"]["parameters"]["properties"]["options"])
        self.assertTrue(tools["fill"]["description"].startswith("Fill out a form field"))


class ToolCallConversionTests(unittest.TestCase):
    def setUp(self):
        self.actions = bid_action_set()

    def test_required_positional_optional_keyword(self):
        self.assertEqual(
            tool_call_to_action("fill", '{"bid": "19", "value": "BNA"}', self.actions),
            "fill('19', 'BNA')",
        )
        self.assertEqual(
            tool_call_to_action("click", {"bid": "12", "modifiers": ["Shift"]}, self.actions),
            "click('12', modifiers=['Shift'])",
        )

    def test_quotes_are_escaped(self):
        action = tool_call_to_action("fill", {"bid": "5", "value": "O'Hare \"Intl\""}, self.actions)
        self.assertEqual(action, "fill('5', 'O\\'Hare \"Intl\"')")

    def test_invalid_calls_raise_readable_errors(self):
        cases = [
            ("fill", "{not json", "not valid JSON"),
            ("fill", {"bid": "1"}, "Missing required argument 'value'"),
            ("fill", {"bid": "1", "value": "x", "colour": "red"}, "Unknown arguments"),
            ("teleport", {}, "not an available action"),
        ]
        for name, args, message in cases:
            with self.subTest(name=name, args=args):
                with self.assertRaisesRegex(ValueError, message):
                    tool_call_to_action(name, args, self.actions)


class NativeAgentTests(unittest.TestCase):
    def test_single_valid_call(self):
        agent, fake = make_native_agent(
            [("Submit is the only button, so I click it.", [call("click", {"bid": "b1"})])]
        )
        action, info = agent.get_action(observation())
        self.assertEqual(action, "click('b1')")
        self.assertEqual(agent.thoughts[-1], "Submit is the only button, so I click it.")
        self.assertEqual(info["stats"]["n_retry"], 0)
        self.assertEqual(info["extra_info"]["tool_calls"], [[{"name": "click", "arguments": '{"bid": "b1"}'}]])
        messages, tools = fake.calls[0]
        prompt = messages[1]["content"]
        self.assertIn("Click Submit", prompt)
        # The action section stays (descriptions + examples), worded for tools.
        self.assertIn("# Action space:\nEach action below is available as a tool", prompt)
        self.assertIn("Examples:", prompt)
        self.assertNotIn("# Concrete Example", prompt)
        self.assertIn("call exactly one tool", messages[0]["content"])
        self.assertEqual(len(tools), 12)

    def test_retries_until_exactly_one_valid_call(self):
        agent, fake = make_native_agent(
            [
                ("Only text, no call.", []),
                ("Two calls.", [call("click", {"bid": "b1"}), call("noop", {})]),
                ("Bad input.", [call("fill", {"bid": "b1"})]),
                ("Now correct.", [call("click", {"bid": "b1"})]),
            ]
        )
        action, info = agent.get_action(observation())
        self.assertEqual(action, "click('b1')")
        self.assertEqual(info["stats"]["n_retry"], 3)
        self.assertEqual(len(info["extra_info"]["tool_errors"]), 3)
        # Each retry shows the model its previous reply and the error.
        last_messages, _ = fake.calls[-1]
        self.assertIn("Missing required argument 'value'", last_messages[-1]["content"])
        self.assertIn("[tool call] fill", last_messages[-2]["content"])

    def test_gives_up_after_max_retries(self):
        agent, fake = make_native_agent([("no call", [])] * 4)
        action, info = agent.get_action(observation())
        self.assertIsNone(action)
        self.assertEqual(info["stats"]["busted_retry"], 1)
        self.assertEqual(len(fake.calls), agent.max_retry)

    def test_rejects_planning_and_self_check(self):
        for other in ("planning", "self_check"):
            with self.subTest(other=other):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    load_experiment_config(
                        "combined", combined=["native_tools", other], env_file=None
                    )


class BackendToolRequestTests(unittest.TestCase):
    def _model(self, thinking="disabled"):
        captured = {}

        class Completions:
            def create(self, **kwargs):
                captured.update(kwargs)
                message = SimpleNamespace(content="I click it.", tool_calls=[call("click", {"bid": "b1"})])
                usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=None)
                return SimpleNamespace(id="r", model="deepseek-flash", system_fingerprint="fp",
                                       usage=usage, choices=[SimpleNamespace(message=message)])

        client = lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        model = DeepSeekChatModel(model_name="deepseek-flash", base_url="x", api_key="secret",
                                  thinking=thinking, client_factory=client)
        return model, captured

    def test_request_sends_tools_with_auto_choice(self):
        model, captured = self._model()
        tools = build_tools(bid_action_set())
        with tracking.set_tracker() as tracker:
            reply = model.call_with_tools([{"role": "user", "content": "go"}], tools)
        self.assertEqual(captured["tool_choice"], "auto")
        self.assertEqual(captured["tools"], tools)
        self.assertEqual(captured["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(reply["content"], "I click it.")
        self.assertEqual(reply["tool_calls"][0].function.name, "click")
        self.assertGreater(tracker.cost, 0)

    def test_thinking_mode_uses_auto(self):
        model, captured = self._model(thinking="enabled")
        model.call_with_tools([{"role": "user", "content": "go"}], [])
        self.assertEqual(captured["tool_choice"], "auto")


if __name__ == "__main__":
    unittest.main()
