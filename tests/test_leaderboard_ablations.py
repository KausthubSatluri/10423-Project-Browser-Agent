import contextlib
import io
import json
import unittest
from unittest.mock import patch

from agentlab.agents import dynamic_prompting as dp
from agentlab.agents.generic_agent.generic_agent_prompt import MainPrompt
from browsergym.experiments.benchmark.configs import DEFAULT_BENCHMARKS

from browser_agents.actions import MINIWOB_BID_ACTIONS, validate_action
from browser_agents.agent import _HarnessMainPrompt, make_agent
from browser_agents.analysis import reference_experiment
from browser_agents.cli import ABLATION_VARIANTS, _config_for, all_variant_combinations, main
from browser_agents.observations import filter_interactive_html

from .helpers import FakeChatModel, observation

PAGE_HTML = """<div bid="1" clickable="" visible=""><button bid="b1">Submit</button></div>"""
CLICK = "<think>go</think><action>click('b1')</action>"


def make(*ablations, answers=()):
    config = _config_for("combined", ["leaderboard", *ablations])
    fake = FakeChatModel(answers)
    with patch(
        "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model", return_value=fake
    ):
        agent = make_agent(config, benchmark=DEFAULT_BENCHMARKS["miniwob"](n_repeats=1))
    return agent, fake


def page():
    return dict(observation(), pruned_html=PAGE_HTML)


def prompt_kwargs(agent):
    return dict(
        action_set=agent.action_set,
        obs_history=[page()],
        actions=[],
        memories=[],
        thoughts=[],
        previous_plan="",
        step=0,
        flags=agent.flags,
    )


def dry_run(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(["run", "--task", "miniwob.click-test", "--seeds", "1", *args])
    return code, json.loads(out.getvalue().split("\nDry run only")[0])


class BaseSelectionTests(unittest.TestCase):
    def test_each_ablation_runs_on_leaderboard(self):
        for name in ABLATION_VARIANTS:
            config = _config_for(name)
            self.assertEqual(config.name, f"leaderboard+{name}")
            self.assertEqual(config.variants, ["leaderboard", name])
            self.assertEqual(config.model.temperature, 0.1)
            self.assertEqual(config.model.thinking, "disabled")
            self.assertEqual(config.max_steps, 10)

    def test_every_combination_loads(self):
        for combo in all_variant_combinations():
            self.assertEqual(
                _config_for("combined", combo).variants, ["leaderboard", *combo]
            )

    def test_original_base_is_still_available(self):
        config = _config_for("planning", base="baseline")
        self.assertEqual((config.name, config.variants), ("planning", ["planning"]))
        self.assertEqual(config.model.temperature, 0.0)
        self.assertEqual(_config_for("baseline").variants, [])
        self.assertEqual(_config_for("leaderboard").name, "leaderboard")

    def test_leaderboard_is_always_first_and_never_repeated(self):
        config = _config_for("combined", ["planning", "leaderboard"])
        self.assertEqual(config.name, "leaderboard+planning")

    def test_dry_runs(self):
        _, rows = dry_run()
        self.assertIn('"leaderboard"', json.dumps(rows))
        _, summary = dry_run("--all-combinations", "--include-baseline")
        self.assertEqual(summary["condition_count"], 32)
        self.assertEqual(summary["conditions"][0], "leaderboard")
        self.assertTrue(
            all(name.startswith("leaderboard+") for name in summary["conditions"][1:])
        )

    def test_analysis_pairs_with_the_matching_base(self):
        self.assertEqual(reference_experiment("leaderboard+planning"), "leaderboard")
        self.assertEqual(reference_experiment("planning"), "baseline")


class OnlyIntendedChangeTests(unittest.TestCase):
    def test_settings_match_leaderboard_except_the_ablation(self):
        base = make()[0]
        changed = {
            "planning": {},
            "self_check": {},
            "short_history": {},
            "reduced_page": {"filter_visible_elements_only": True},
            "coordinates": {"extract_coords": "center"},
        }
        for name, differences in changed.items():
            agent = make(name)[0]
            self.assertEqual(vars(agent.flags.obs), vars(base.flags.obs) | differences)
            removed = set(MINIWOB_BID_ACTIONS) if name == "coordinates" else set()
            self.assertEqual(
                set(agent.action_set.action_set), set(base.action_set.action_set) - removed
            )

    def test_other_prompts_are_exactly_agentlabs(self):
        for names in ((), ("planning",), ("self_check",), ("short_history",)):
            kwargs = prompt_kwargs(make(*names)[0])
            self.assertEqual(
                str(_HarnessMainPrompt(**kwargs).prompt), str(MainPrompt(**kwargs).prompt)
            )


class PlanningAndReviewTests(unittest.TestCase):
    def test_planner_sees_html_and_axtree(self):
        agent, fake = make("planning", answers=["<plan>1. Submit</plan>", CLICK])
        agent.get_action(page())
        planner, actor = str(fake.calls[0][1]), str(fake.calls[1][1])
        self.assertIn(PAGE_HTML, planner)
        self.assertIn("[b1] button 'Submit'", planner)
        self.assertIn("1. Submit", actor)

    def test_reviewer_sees_html_and_axtree(self):
        review = "<decision>accept</decision><action>click('b1')</action>"
        agent, fake = make("self_check", answers=[CLICK, review])
        action, _ = agent.get_action(page())
        self.assertEqual(action, "click('b1')")
        reviewer = str(fake.calls[1][1])
        self.assertIn(PAGE_HTML, reviewer)
        self.assertIn("[b1] button 'Submit'", reviewer)

    def test_short_history_shows_only_the_last_k_actions(self):
        answers = [f"<think>t</think><action>click('x{i}')</action>" for i in range(6)]
        agent, fake = make("short_history", answers=answers)
        for _ in range(6):
            agent.get_action(page())
        last = str(fake.calls[-1][1])
        self.assertEqual([i for i in range(5) if f"click('x{i}')" in last], [2, 3, 4])


class CoordinateTests(unittest.TestCase):
    def test_no_bid_instructions_or_actions_remain(self):
        agent, _ = make("coordinates")
        prompt = str(_HarnessMainPrompt(**prompt_kwargs(agent)).prompt)
        for text in (
            "Always use bid",
            "Make sure to use bid",
            "through bid",
            "click('a324')",
            'the bid "a324"',
            "click(bid",
            "fill(bid",
        ):
            self.assertNotIn(text, prompt)
        self.assertIn("mouse_click(125, 210)", prompt)
        self.assertIn("center coordinates are provided", prompt)
        self.assertNotIn("mouse_drag_and_drop", agent.action_set.action_set)
        for action in agent.action_set.action_set.values():
            self.assertNotIn("bid", action.signature)

    def test_bid_actions_are_rejected_and_scroll_is_allowed(self):
        agent, _ = make("coordinates")
        for action in ("click('b1')", "fill('b1', 'x')"):
            with self.assertRaises(Exception):
                agent.action_set.to_python_code(action)
        for action in ("scroll(0, 100)", "mouse_click(10, 20)", "keyboard_type('x')"):
            self.assertEqual(
                validate_action(action, agent.action_set, coordinate_mode=True), action
            )

    def test_leaderboard_actions_are_not_changed_by_coordinates(self):
        make("coordinates")
        self.assertIn("click", make()[0].action_set.action_set)

    def test_coordinate_guidance_applies_to_combinations(self):
        agent, _ = make("coordinates", "reduced_page")
        example = dp.ActionPrompt(agent.action_set, agent.flags.action).prompt
        self.assertIn("uses viewport coordinates", example)


class ReducedHtmlTests(unittest.TestCase):
    def test_removes_text_not_attached_to_a_control(self):
        result = filter_interactive_html(
            '<div id="area"><table><tr><td>SECRET</td></tr></table>'
            "<p>filler</p><span>far</span>"
            '<label>Username</label><input bid="16" id="u"/>'
            '<button bid="20"><b>Login</b></button></div>'
        )
        for text in ("SECRET", "filler", "far", "<table"):
            self.assertNotIn(text, result)
        for text in ('id="area"', "Username", 'bid="16"', 'bid="20"', "Login"):
            self.assertIn(text, result)

    def test_keeps_clickable_elements_and_next_text(self):
        result = filter_interactive_html(
            '<div>one<span bid="5" clickable="">Go</span>two<p>three</p></div>'
        )
        self.assertIn('bid="5"', result)
        self.assertIn("one", result)
        self.assertIn("two", result)
        self.assertNotIn("three", result)

    def test_identical_text_elsewhere_is_still_removed(self):
        result = filter_interactive_html(
            "<div><p><i>Same</i></p><p>x</p><button>Same</button></div>"
        )
        self.assertEqual(result.count("Same"), 1)

    def test_page_without_controls_is_unchanged(self):
        source = "<div><p>12am</p></div>"
        self.assertEqual(filter_interactive_html(source), source)

    def test_agent_reduces_both_views(self):
        agent, _ = make("reduced_page")
        full = dict(
            page(),
            pruned_html="<div><p>SECRET</p><p>x</p><button bid='b1'>Submit</button></div>",
            axtree_txt="Root\n\tStaticText 'SECRET'\n\tStaticText 'x'\n\t[b1] button 'Submit'",
        )
        with patch(
            "agentlab.agents.generic_agent.generic_agent.GenericAgent.obs_preprocessor",
            new=lambda self, obs: dict(obs),
        ):
            result = agent.obs_preprocessor(full)
        for key in ("pruned_html", "axtree_txt"):
            self.assertNotIn("SECRET", result[key])
            self.assertIn("b1", result[key])
        self.assertGreater(
            agent.last_observation_stats["observation_char_reduction_fraction"], 0
        )


if __name__ == "__main__":
    unittest.main()
