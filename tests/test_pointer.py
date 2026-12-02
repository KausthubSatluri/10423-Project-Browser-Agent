import unittest

from browser_agents.pointer import Pointer

from .test_leaderboard_ablations import dry_run, make


def after(*actions):
    pointer = Pointer()
    for action in actions:
        pointer.update(action)
    return pointer.text()


class PointerTests(unittest.TestCase):
    def test_start_move_and_drag(self):
        self.assertIn("not been moved", after())
        self.assertEqual(after("mouse_move(116, 190)"), "The mouse is at (116,190) and no button is held.")
        held = after("mouse_move(1, 2)", "mouse_down(1, 2)", "mouse_move(x=30.5, y=40)")
        self.assertEqual(held, "The mouse is at (30.5,40) and the left button is held down.")
        self.assertIn("no button", after("mouse_down(1, 2)", "mouse_up(3, 4)"))

    def test_buttons_are_tracked_separately(self):
        text = after("mouse_down(1, 2, button='right')", "mouse_click(5, 6)")
        self.assertEqual(text, "The mouse is at (5,6) and the right button is held down.")

    def test_bid_clicks_move_the_mouse_and_other_actions_do_not(self):
        self.assertEqual(after("mouse_move(1, 2)", "click('15')"), "The mouse is over [15] and no button is held.")
        same = after("mouse_down(1, 2)", "keyboard_press('Home')", "scroll(0, 100)", "noop()", "fill('3', 'x')")
        self.assertEqual(same, "The mouse is at (1,2) and the left button is held down.")

    def test_errors_and_bad_actions(self):
        pointer = Pointer()
        pointer.update("mouse_down(1, 2)")
        pointer.update("mouse_up(5, 6)", error="timeout")
        self.assertEqual(pointer.text(), "The mouse position is unknown and the left button is held down.")
        pointer.update("not an action(")
        pointer.update(None)

    def test_off_by_default_and_named(self):
        self.assertFalse(make()[0].harness_config.show_pointer)
        _, rows = dry_run("--variant", "leaderboard", "--positions", "shapes", "--pointer")
        self.assertIn("positions_shapes+pointer", rows[0]["experiment"])


if __name__ == "__main__":
    unittest.main()
