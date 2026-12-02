import contextlib
import io
import unittest

import playwright.sync_api
from agentlab.agents import dynamic_prompting as dp

from browser_agents.agent import _agentlab_observation
from browser_agents.cli import main
from browser_agents.config import load_experiment_config
from browser_agents.page_state import (
    MAX_SCROLL_AREAS,
    MAX_SELECTED_CHARS,
    format_page_state,
    read_page_state,
)

from .test_change_note import make_agent, page, run, section


def area(top, maximum=200, name="[13] textarea"):
    return {"name": name, "top": top, "max": maximum}


class FormatTests(unittest.TestCase):
    def test_nothing_selected_or_scrollable(self):
        for selected in ("", "\n "):
            self.assertEqual(
                format_page_state({"selected": selected, "areas": []}), "Selected text: none"
            )

    def test_selected_text_is_quoted_on_one_line(self):
        text = format_page_state({"selected": 'Felis "a"\nb', "areas": []})
        self.assertEqual(text, 'Selected text: "Felis \\"a\\"\\nb"')

    def test_long_selection_is_cut(self):
        text = format_page_state({"selected": "z" * (MAX_SELECTED_CHARS + 1), "areas": []})
        self.assertEqual(text.count("z"), MAX_SELECTED_CHARS)
        self.assertTrue(text.endswith("(cut short)"))

    def test_scroll_positions(self):
        cases = {
            0: "at the top (0%)",
            0.5: "at the top (0%)",
            2: "1% of the way down",
            100: "50% of the way down",
            198.5: "99% of the way down",
            199.5: "at the bottom (100%)",
            200: "at the bottom (100%)",
        }
        for top, expected in cases.items():
            text = format_page_state({"selected": "", "areas": [area(top)]})
            self.assertEqual(
                text.splitlines()[1], f"Scroll position of [13] textarea: {expected}"
            )

    def test_number_of_areas_is_capped(self):
        text = format_page_state({"selected": "", "areas": [area(0)] * (MAX_SCROLL_AREAS + 5)})
        self.assertEqual(text.count("Scroll position"), MAX_SCROLL_AREAS)

    def test_unreadable_page_gives_no_state(self):
        class BrokenPage:
            def evaluate(self, *args):
                raise playwright.sync_api.Error("Execution context was destroyed")

        with self.assertLogs("browser_agents.page_state", "WARNING"):
            self.assertEqual(read_page_state(BrokenPage()), "")


class PromptTests(unittest.TestCase):
    def test_section_follows_focused_element(self):
        agent, fake = make_agent("off")
        prompt, _ = run(agent, fake, [dict(page(), page_state="Selected text: none")])
        observation = section(
            prompt, "# Observation of current step:", "# History of interaction"
        )
        self.assertIn("## Page state:\nSelected text: none\n", observation)
        self.assertLess(
            observation.index("Focused element:"), observation.index("## Page state:")
        )

    def test_without_state_observation_matches_agentlab(self):
        agent, _ = make_agent("off")
        flags = agent.flags.obs
        for obs in (page(), dict(page(), page_state=""), page(error="boom")):
            self.assertEqual(
                dp.Observation(obs, flags).prompt, _agentlab_observation(obs, flags).prompt
            )

    def test_only_the_current_state_is_shown(self):
        agent, fake = make_agent("off")
        prompt, _ = run(
            agent,
            fake,
            [dict(page(), page_state="OLD STATE"), dict(page(), page_state="NEW STATE")],
        )
        self.assertNotIn("OLD STATE", prompt)
        self.assertEqual(prompt.count("NEW STATE"), 1)

    def test_state_change_counts_as_a_page_change(self):
        agent, fake = make_agent("off")
        _, processed = run(
            agent,
            fake,
            [dict(page(), page_state=s) for s in ("at the top", "at the bottom", "at the bottom")],
        )
        self.assertEqual([p["page_unchanged"] for p in processed], [False, False, True])


class ConfigTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(load_experiment_config("leaderboard", env_file=None).show_page_state)

    def test_cli_flag_names_the_run(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(
                ["run", "--variant", "leaderboard", "--task", "miniwob.click-test",
                 "--seeds", "1", "--page-state"]
            )
        self.assertEqual(code, 0)
        self.assertIn('"leaderboard+page_state"', out.getvalue())
        self.assertIn('"show_page_state": true', out.getvalue())


if __name__ == "__main__":
    unittest.main()
