import unittest

from browsergym.core.action.highlevel import HighLevelActionSet

from browser_agents.actions import validate_coordinate_action
from browser_agents.agent import make_prompt_flags
from browser_agents.config import load_experiment_config
from agentlab.agents import dynamic_prompting as dp


class ActionTests(unittest.TestCase):
    def test_coordinate_action_validation(self):
        self.assertEqual(validate_coordinate_action("mouse_click(12, 20)"), "mouse_click(12, 20)")
        with self.assertRaises(ValueError):
            validate_coordinate_action("click('b1')")
        with self.assertRaises(ValueError):
            validate_coordinate_action("mouse_click(x, 20)")
        with self.assertRaises(ValueError):
            validate_coordinate_action("mouse_click(1, 2); mouse_click(3, 4)")

    def test_coordinate_prompt_has_no_bid_action_guidance(self):
        flags = make_prompt_flags(load_experiment_config("coordinates", env_file=None))
        action_set = flags.action.action_set.make_action_set()
        prompt = dp.ActionPrompt(action_set, flags.action).prompt
        self.assertIn("uses viewport coordinates", prompt)
        self.assertNotIn("primary way of referring to\nelements in the page is through bid", prompt)


if __name__ == "__main__":
    unittest.main()

