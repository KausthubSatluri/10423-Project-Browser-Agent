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

    def test_leaderboard_with_native_tools(self):
        config = load_experiment_config(
            "combined", combined=["leaderboard", "native_tools"], env_file=None
        )
        self.assertEqual(config.model.temperature, 0.1)
        benchmark = DEFAULT_BENCHMARKS["miniwob"](n_repeats=1)
        with patch(
            "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model",
            return_value=FakeChatModel([]),
        ):
            agent = make_agent(config, benchmark=benchmark)
        # Same observation and action set as the leaderboard run...
        self.assertTrue(agent.flags.obs.use_html)
        self.assertEqual(tuple(agent.flags.action.action_set.subsets), ("miniwob_all",))
        # ...but actions are offered as tools, and the text-format examples are gone.
        names = {t["function"]["name"] for t in agent.tools}
        self.assertEqual(names, set(agent.action_set.action_set))
        self.assertIn("mouse_click", names)
        self.assertFalse(agent.flags.use_concrete_example)
        self.assertFalse(agent.flags.use_abstract_example)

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

    def test_think_history_option(self):
        config = load_experiment_config(
            "combined", combined=["leaderboard", "native_tools"], env_file=None
        )
        config.use_think_history = True
        from browser_agents.agent import make_prompt_flags
        self.assertTrue(make_prompt_flags(config).obs.use_think_history)


if __name__ == "__main__":
    unittest.main()
