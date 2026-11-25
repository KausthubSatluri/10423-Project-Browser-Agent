import unittest
from unittest.mock import patch

from browsergym.experiments.benchmark.configs import DEFAULT_BENCHMARKS

from browser_agents.agent import make_agent
from browser_agents.config import load_experiment_config

from .helpers import FakeChatModel


class LeaderboardSetupTests(unittest.TestCase):
    def make(self):
        config = load_experiment_config("leaderboard", env_file=None)
        benchmark = DEFAULT_BENCHMARKS["miniwob"](n_repeats=1)
        with patch(
            "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model",
            return_value=FakeChatModel([]),
        ):
            return make_agent(config, benchmark=benchmark)

    def test_matches_agentlab_miniwob_setup(self):
        agent = self.make()
        obs = agent.flags.obs
        self.assertTrue(obs.use_html)
        self.assertTrue(obs.use_ax_tree)
        self.assertFalse(obs.use_screenshot)
        self.assertFalse(obs.use_think_history)  # FLAGS_GPT_4o preset value
        self.assertEqual(tuple(agent.flags.action.action_set.subsets), ("miniwob_all",))
        self.assertIn("mouse_click", agent.action_set.action_set)
        self.assertIn("click", agent.action_set.action_set)
        self.assertEqual(agent.harness_config.model.thinking, "disabled")

    def test_standalone_only(self):
        with self.assertRaisesRegex(ValueError, "standalone"):
            load_experiment_config("combined", combined=["leaderboard", "short_history"], env_file=None)

    def test_baseline_unchanged(self):
        config = load_experiment_config("baseline", env_file=None)
        benchmark = DEFAULT_BENCHMARKS["miniwob"](n_repeats=1)
        with patch(
            "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model",
            return_value=FakeChatModel([]),
        ):
            agent = make_agent(config, benchmark=benchmark)
        self.assertFalse(agent.flags.obs.use_html)
        self.assertEqual(tuple(agent.flags.action.action_set.subsets), ("bid",))


if __name__ == "__main__":
    unittest.main()
