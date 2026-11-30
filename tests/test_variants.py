import os
import unittest
from unittest.mock import patch

from browser_agents.agent import DeepSeekGenericAgent, make_prompt_flags
from browser_agents.config import load_experiment_config

from .helpers import FakeChatModel, observation


def make_test_agent(variant, responses, combined=None):
    config = load_experiment_config(variant, combined=combined, env_file=None)
    fake = FakeChatModel(responses)
    with patch(
        "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model", return_value=fake
    ):
        agent = DeepSeekGenericAgent(config, make_prompt_flags(config))
    return agent, fake


class VariantTests(unittest.TestCase):
    def test_persistent_plan_and_reset(self):
        agent, fake = make_test_agent(
            "planning",
            [
                "<plan>1. Find Submit. 2. Click it.</plan>",
                "<think>following plan</think><action>click('b1')</action>",
            ],
        )
        action, info = agent.get_action(observation())
        self.assertEqual(action, "click('b1')")
        self.assertIn("Find Submit", agent.plan)
        self.assertEqual(len(fake.calls), 2)
        agent.reset(seed=2)
        self.assertEqual(agent.plan, "No plan yet")
        self.assertEqual(agent.actions, [])

    def test_self_check_acceptance(self):
        agent, _ = make_test_agent(
            "self_check",
            [
                "<think>click it</think><action>click('b1')</action>",
                "<decision>accept</decision><action>click('b1')</action>",
            ],
        )
        action, info = agent.get_action(observation())
        self.assertEqual(action, "click('b1')")
        self.assertTrue(info["extra_info"]["review_accepted"])

    def test_self_check_revision(self):
        obs = observation()
        obs["axtree_txt"] += "\n[b2] button 'Cancel' visible"
        agent, _ = make_test_agent(
            "self_check",
            [
                "<think>wrong</think><action>click('b2')</action>",
                "<decision>revise</decision><action>click('b1')</action>",
            ],
        )
        action, info = agent.get_action(obs)
        self.assertEqual(action, "click('b1')")
        self.assertFalse(info["extra_info"]["review_accepted"])
        self.assertEqual(agent.actions[-1], "click('b1')")

    def test_self_check_retries_an_unknown_action(self):
        agent, fake = make_test_agent(
            "self_check",
            [
                "<think>click it</think><action>click('b1')</action>",
                "<decision>revise</decision><action>mouse_drag(1, 2)</action>",
                "<decision>accept</decision><action>click('b1')</action>",
            ],
        )

        action, info = agent.get_action(observation())

        self.assertEqual(action, "click('b1')")
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual(info["stats"]["review_parser_failures"], 1)

    def test_history_truncation(self):
        agent, _ = make_test_agent("short_history", [])
        agent.obs_history = [{"i": i} for i in range(6)]
        agent.actions = [f"a{i}" for i in range(6)]
        agent.memories = [None] * 6
        agent.thoughts = [f"t{i}" for i in range(6)]
        agent._truncate_history()
        self.assertEqual([x["i"] for x in agent.obs_history], [3, 4, 5])
        self.assertEqual(agent.actions, ["a3", "a4", "a5"])


if __name__ == "__main__":
    unittest.main()

