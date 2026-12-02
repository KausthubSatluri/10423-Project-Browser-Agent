import unittest
from unittest.mock import patch

from browser_agents.cli import ABLATION_VARIANTS, _config_for, all_variant_combinations
from browser_agents.observations import clean_axtree, clean_html

from .test_leaderboard_ablations import dry_run, make, page

ROOT = "RootWebArea 'Simple Algebra Task', focused"
HEAD = '<head bid="1">\n <title bid="2">\n  Simple Algebra Task\n </title>\n</head>\n'


class CleanAxtreeTests(unittest.TestCase):
    def test_drops_only_redundant_lines(self):
        source = (
            "RootWebArea 'Find Word Task', focused\n"
            "\t[13] paragraph ''\n"
            "\t\tStaticText 'Sem eu vivamus velit'\n"
            "\t\t\tInlineTextBox 'Sem eu'\n"
            "\t\t\tInlineTextBox 'vivamus velit'\n"
            "\t\tStaticText ''\n"
            "\t[14] textbox ''\n"
            "\t[15] button 'Submit'\n"
            "\t\tStaticText 'Submit'\n"
            "\t\t\tInlineTextBox 'Submit'\n"
            "\t[19] image ''"
        )
        self.assertEqual(
            clean_axtree(source),
            "RootWebArea 'Find Word Task', focused\n"
            "\t[13] paragraph ''\n"
            "\t\tStaticText 'Sem eu vivamus velit'\n"
            "\t[14] textbox ''\n"
            "\t[15] button 'Submit'\n"
            "\t[19] image ''",
        )

    def test_keeps_text_whose_name_uses_double_quotes(self):
        source = "Root ''\n\tStaticText \"it's here\""
        self.assertEqual(clean_axtree(source), source)


class CleanHtmlTests(unittest.TestCase):
    def test_keeps_task_text_and_removes_spacing_and_repeated_title(self):
        html = HEAD + (
            '<div bid="13" id="math-problem" visible="">\n x - 2 = 74\n</div>\n'
            '<input bid="16" type="text" value=""/>'
        )
        self.assertEqual(
            clean_html(html, ROOT),
            '<div bid="13" id="math-problem" visible="">x - 2 = 74</div>\n'
            '<input bid="16" type="text" value=""/>',
        )

    def test_keeps_empty_and_hidden_elements(self):
        html = (
            '<span bid="14" id="visual-1" visible="">\n'
            ' <span bid="15" class="addition-block" visible="">\n </span>\n'
            ' <span bid="16" class="addition-block" visible="">\n </span>\n'
            "</span>\n"
            '<div bid="17">\n Offscreen flight $99\n</div>'
        )
        result = clean_html(html, ROOT)
        self.assertEqual(result.count('class="addition-block"'), 2)
        self.assertIn('<div bid="17">Offscreen flight $99</div>', result)

    def test_keeps_head_unless_it_only_repeats_the_title(self):
        self.assertIn("<title", clean_html(HEAD, "RootWebArea 'Other', focused"))
        self.assertIn("<title", clean_html(HEAD, ""))
        extra = HEAD.replace("</head>", '<meta name="x"/></head>')
        self.assertIn("<title", clean_html(extra, ROOT))

    def test_keeps_spacing_in_pre_and_textarea(self):
        for tag in ("pre", "textarea"):
            block = f'<{tag} bid="5">  one\n\n   two  </{tag}>'
            self.assertIn(block, clean_html(f"<div>\n  {block}\n</div>", ROOT))

    def test_never_joins_separate_texts(self):
        result = clean_html("<p>\n 5\n <b>\n  6\n </b>\n 7\n</p>", ROOT)
        self.assertEqual(result, "<p>\n5\n<b>6</b>\n7\n</p>")

    def test_second_pass_changes_nothing(self):
        once = clean_html(HEAD + "<div>\n a &lt; b\n <i>\n  c\n </i>\n</div>", ROOT)
        self.assertIn("a &lt; b", once)
        self.assertEqual(clean_html(once, ROOT), once)


class CleanPageVariantTests(unittest.TestCase):
    def test_settings_and_actions_match_leaderboard(self):
        base, agent = make()[0], make("clean_page")[0]
        self.assertEqual(vars(agent.flags.obs), vars(base.flags.obs))
        self.assertEqual(
            set(agent.action_set.action_set), set(base.action_set.action_set)
        )

    def test_runs_on_the_chosen_base(self):
        self.assertEqual(_config_for("clean_page").name, "leaderboard+clean_page")
        self.assertEqual(_config_for("clean_page", base="baseline").name, "clean_page")
        _, rows = dry_run("--variant", "clean_page")
        self.assertEqual(rows[0]["experiment"], "leaderboard+clean_page")

    def test_the_five_ablations_are_unchanged(self):
        self.assertNotIn("clean_page", ABLATION_VARIANTS)
        self.assertEqual(len(all_variant_combinations()), 31)

    def test_cannot_be_combined_with_reduced_page(self):
        with self.assertRaises(ValueError):
            _config_for("combined", ["reduced_page", "clean_page"])

    def test_agent_cleans_both_views_and_keeps_the_text(self):
        agent, _ = make("clean_page")
        full = dict(
            page(),
            pruned_html=HEAD + "<div>\n <p>\n  SECRET\n </p>\n <button bid='b1'>\n  Go\n </button>\n</div>",
            axtree_txt=ROOT + "\n\tStaticText 'SECRET'\n\t[b1] button 'Go'\n\t\tStaticText 'Go'",
        )
        with patch(
            "agentlab.agents.generic_agent.generic_agent.GenericAgent.obs_preprocessor",
            new=lambda self, obs: dict(obs),
        ):
            result = agent.obs_preprocessor(full)
        self.assertEqual(
            result["pruned_html"],
            '<div>\n<p>SECRET</p>\n<button bid="b1">Go</button>\n</div>',
        )
        self.assertEqual(
            result["axtree_txt"], ROOT + "\n\tStaticText 'SECRET'\n\t[b1] button 'Go'"
        )
        self.assertGreater(
            agent.last_observation_stats["observation_token_reduction_fraction_estimated"], 0
        )


if __name__ == "__main__":
    unittest.main()
