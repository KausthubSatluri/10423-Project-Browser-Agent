import unittest

from browser_agents.cli import _config_for
from browser_agents.positions import MAX_SHAPES, format_positions

from .test_leaderboard_ablations import dry_run, make


def state(shapes=()):
    return {"width": 332, "height": 214, "shapes": list(shapes)}


CIRCLE = {"tag": "circle", "attrs": {"fill": "blue"}, "text": "", "box": [10, 20, 30, 40], "points": None}


class FormatTests(unittest.TestCase):
    def test_uses_mouse_units_everywhere(self):
        text = format_positions(state([CIRCLE]), 1.5, "shapes")
        self.assertIn("x 0 to 498, y 0 to 321", text)
        self.assertIn('- circle fill="blue" center=(30,45) box=(15,30,45,60)', text)

    def test_points_and_text_are_shown(self):
        line = dict(CIRCLE, tag="line", points=[[0, 0], [10, 20]])
        label = dict(CIRCLE, tag="text", text="5", attrs={})
        text = format_positions(state([line, label]), 1.5, "shapes")
        self.assertIn("points=(0,0) (15,30)", text)
        self.assertIn('- text "5" center=', text)

    def test_boxes_explains_the_conversion_and_lists_no_shapes(self):
        text = format_positions(state([CIRCLE]), 1.5, "boxes")
        self.assertIn("multiply them by 1.5", text)
        self.assertNotIn("- circle", text)

    def test_long_lists_are_cut_and_say_so(self):
        text = format_positions(state([CIRCLE] * (MAX_SHAPES + 3)), 1.5, "shapes")
        self.assertEqual(text.count("- circle"), MAX_SHAPES)
        self.assertIn("3 more shapes not shown", text)

    def test_pages_without_shapes_do_not_mention_svg(self):
        self.assertNotIn("SVG", format_positions(state(), 1.5, "shapes"))


class OptionTests(unittest.TestCase):
    def test_off_by_default_and_actions_never_change(self):
        base = make()[0]
        self.assertEqual(base.harness_config.show_positions, "off")
        self.assertEqual(base.flags.obs.extract_coords, "False")
        self.assertIn("click", base.action_set.action_set)

    def test_names_and_combination_with_page_state(self):
        for mode in ("boxes", "shapes"):
            _, rows = dry_run("--variant", "leaderboard", "--positions", mode)
            self.assertEqual(rows[0]["experiment"], f"leaderboard+positions_{mode}")
        _, rows = dry_run("--variant", "leaderboard", "--page-state", "--positions", "shapes")
        self.assertIn("page_state", rows[0]["experiment"])
        self.assertIn("positions_shapes", rows[0]["experiment"])

    def test_cannot_combine_with_coordinates(self):
        config = _config_for("coordinates")
        config.show_positions = "boxes"
        with self.assertRaises(ValueError):
            config.validate()


if __name__ == "__main__":
    unittest.main()
