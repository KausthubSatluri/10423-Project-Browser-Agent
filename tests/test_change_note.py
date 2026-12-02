import contextlib
import io
import json
import unittest
from unittest.mock import patch

from agentlab.agents import dynamic_prompting as dp

from browser_agents.agent import (
    CHANGE_NOTE,
    DeepSeekGenericAgent,
    _agentlab_history_step,
    make_prompt_flags,
)
from browser_agents.cli import main
from browser_agents.config import load_experiment_config

from .helpers import FakeChatModel, observation

ANSWER = "<think>try submit</think><action>click('b1')</action>"
PASSTHROUGH = patch(
    "agentlab.agents.generic_agent.generic_agent.GenericAgent.obs_preprocessor",
    new=lambda self, obs: dict(obs),
)


def make_agent(change_note: str, answers=None):
    config = load_experiment_config("leaderboard", env_file=None)
    config.change_note = change_note
    fake = FakeChatModel(answers or [ANSWER] * 4)
    with patch(
        "browser_agents.deepseek_backend.DeepSeekModelArgs.make_model", return_value=fake
    ):
        agent = DeepSeekGenericAgent(config, make_prompt_flags(config))
    return agent, fake


def page(axtree="[b1] button 'Submit'", error=""):
    obs = observation()
    obs["axtree_txt"] = axtree
    obs["last_action_error"] = error
    return obs


def run(agent, fake, pages):
    """Preprocess each page and ask for an action; return the last prompt text."""
    with PASSTHROUGH:
        processed = [agent.obs_preprocessor(p) for p in pages]
    for obs in processed:
        agent.get_action(obs)
    return str(fake.calls[-1][1]), processed


class ChangeNoteTests(unittest.TestCase):
    def test_note_after_unchanged_page(self):
        agent, fake = make_agent("history")
        prompt, processed = run(agent, fake, [page(), page()])
        self.assertEqual([p["page_unchanged"] for p in processed], [False, True])
        history = prompt.split("# History of interaction with the task:")[1]
        self.assertIn(CHANGE_NOTE, history.split("# Action space")[0])
        # The note sits under the action it refers to.
        self.assertLess(history.index("click('b1')"), history.index(CHANGE_NOTE))

    def test_no_note_when_page_changed(self):
        agent, fake = make_agent("history")
        prompt, processed = run(agent, fake, [page(), page("[b2] text 'Done'")])
        self.assertFalse(processed[1]["page_unchanged"])
        self.assertNotIn(CHANGE_NOTE, prompt)

    def test_no_note_when_action_errored(self):
        agent, fake = make_agent("history")
        prompt, processed = run(agent, fake, [page(), page(error="Element is not visible")])
        self.assertFalse(processed[1]["page_unchanged"])
        self.assertNotIn(CHANGE_NOTE, prompt)
        self.assertIn("Element is not visible", prompt)

    def test_flag_off_logs_but_prompt_unchanged(self):
        agent, fake = make_agent("off")
        prompt, processed = run(agent, fake, [page(), page()])
        self.assertTrue(processed[1]["page_unchanged"])  # still logged
        self.assertEqual(processed[1]["change_note"], "")
        self.assertNotIn(CHANGE_NOTE, prompt)

    def test_without_note_history_matches_agentlab(self):
        """With no note on the observation, a step renders exactly as AgentLab's own class."""
        agent, _ = make_agent("off")
        flags = agent.flags.obs
        for current in (page(), dict(page(), change_note=""), page(error="boom")):
            args = (page(), current, "click('b1')", None, "thought", flags)
            self.assertEqual(
                dp.HistoryStep(*args).prompt, _agentlab_history_step(*args).prompt
            )

    def test_reset_forgets_previous_page(self):
        agent, _ = make_agent("history")
        with PASSTHROUGH:
            agent.obs_preprocessor(page())
            agent.reset(seed=1)
            first = agent.obs_preprocessor(page())
        self.assertFalse(first["page_unchanged"])

    def _dry_run_names(self, *flags):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(
                ["run", "--variant", "leaderboard", "--task", "miniwob.click-test",
                 "--seeds", "1", *flags]
            )
        self.assertEqual(code, 0)
        return json.dumps(json.loads(out.getvalue().split("\nDry run only")[0]))

    def test_cli_flag_names_the_run(self):
        self.assertIn('"leaderboard+change_note"', self._dry_run_names("--change-note"))
        self.assertIn(
            '"leaderboard+change_note_prominent"',
            self._dry_run_names("--change-note", "prominent"),
        )

    def test_unknown_mode_rejected(self):
        config = load_experiment_config("leaderboard", env_file=None)
        config.change_note = "loud"
        with self.assertRaisesRegex(ValueError, "change_note"):
            config.validate()


SCROLL = "<think>scroll</think><action>scroll(0, 100)</action>"


def section(prompt, start, end):
    return prompt.split(start)[1].split(end)[0]


class ProminentChangeNoteTests(unittest.TestCase):
    def test_note_sits_under_goal_before_page(self):
        agent, fake = make_agent("prominent")
        prompt, _ = run(agent, fake, [page(), page()])
        before_page = section(prompt, "## Goal:", "# Observation of current step:")
        self.assertIn("## Extra instructions:", before_page)
        self.assertIn("your recent action click('b1') did not change the page text", before_page)
        # No per-step notes in the history in this mode.
        self.assertNotIn(CHANGE_NOTE, prompt)

    def test_counts_actions_in_a_row(self):
        agent, fake = make_agent("prominent")
        prompt, _ = run(agent, fake, [page(), page(), page()])
        self.assertIn("your 2 recent actions (click('b1'), click('b1'))", prompt)

    def test_scroll_neither_counts_nor_resets(self):
        agent, fake = make_agent("prominent", [ANSWER, SCROLL, ANSWER, ANSWER])
        prompts = []
        with PASSTHROUGH:
            processed = [agent.obs_preprocessor(page()) for _ in range(4)]
        for obs in processed:
            agent.get_action(obs)
            prompts.append(str(fake.calls[-1][1]))
        self.assertIn("your recent action click('b1')", prompts[1])  # after click
        self.assertIn("your recent action click('b1')", prompts[2])  # after scroll: unchanged count
        self.assertIn("your 2 recent actions (click('b1'), click('b1'))", prompts[3])
        self.assertNotIn("scroll(0, 100)) did not", prompts[3])

    def test_page_change_clears_note(self):
        agent, fake = make_agent("prominent")
        prompt, _ = run(agent, fake, [page(), page(), page("[b2] text 'Done'")])
        self.assertNotIn("did not change the page text", prompt)
        self.assertNotIn("## Extra instructions:", prompt)

    def test_error_clears_note(self):
        agent, fake = make_agent("prominent")
        prompt, _ = run(agent, fake, [page(), page(), page(error="boom")])
        self.assertNotIn("did not change the page text", prompt)

    def test_note_logged_in_extra_info(self):
        agent, fake = make_agent("prominent")
        with PASSTHROUGH:
            processed = [agent.obs_preprocessor(page()) for _ in range(2)]
        _, first = agent.get_action(processed[0])
        _, second = agent.get_action(processed[1])
        self.assertEqual(first.extra_info["change_note"], "")
        self.assertIn("did not change", second.extra_info["change_note"])

    def test_reset_clears_run(self):
        agent, fake = make_agent("prominent")
        run(agent, fake, [page(), page()])
        agent.reset(seed=1)
        self.assertEqual(agent._unchanged_run, [])


if __name__ == "__main__":
    unittest.main()
