import unittest

from browser_agents.observations import clean_axtree, filter_interactive_axtree, prompt_reduction


class ObservationTests(unittest.TestCase):
    def test_interactive_filter_preserves_ids_and_labels(self):
        source = """[root] WebArea 'Form'
  [h1] heading 'Registration'
  [l1] StaticText 'Email address'
  [b1] textbox '' visible
  [x1] image 'decorative' visible
  [b2] button 'Submit' visible clickable"""
        result = filter_interactive_axtree(source)
        self.assertIn("[b1]", result)
        self.assertIn("[b2]", result)
        self.assertIn("Email address", result)
        self.assertNotIn("decorative", result)
        self.assertLess(len(result), len(source))
        self.assertGreater(prompt_reduction(source, result)["observation_char_reduction_fraction"], 0)

    def test_label_sibling_text_is_kept(self):
        # Real login-user layout: the label's text is nested one level deeper
        # and sits three lines above the textbox.
        source = (
            "RootWebArea 'Login User Task', focused\n"
            "\t[14] paragraph '', visible\n"
            "\t\t[15] LabelText '', visible\n"
            "\t\t\tStaticText 'Username'\n"
            "\t\t\t\tInlineTextBox 'Username'\n"
            "\t\t[16] textbox '', clickable, visible\n"
            "\t[20] button 'Login', clickable, visible\n"
            "\t\tInlineTextBox 'Login'"
        )
        result = filter_interactive_axtree(source)
        self.assertIn("[15] LabelText", result)
        self.assertIn("StaticText 'Username'", result)
        self.assertNotIn("InlineTextBox", result)

    def test_page_text_mentioning_a_role_is_not_a_control(self):
        source = (
            "RootWebArea 'Task'\n"
            "\tStaticText 'Click the button below'\n"
            "\tStaticText 'filler'\n"
            "\tStaticText 'filler 2'\n"
            "\t[5] button 'OK', clickable, visible"
        )
        result = filter_interactive_axtree(source)
        self.assertNotIn("Click the button below", result)
        self.assertIn("[5] button", result)

    def test_page_without_controls_is_returned_unchanged(self):
        source = "RootWebArea 'Daily Calendar Task'\n\tStaticText '12am'\n\tStaticText 'Meeting'"
        self.assertEqual(filter_interactive_axtree(source), source)

    def test_clean_page_drops_only_redundant_lines(self):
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
        result = clean_axtree(source)
        self.assertEqual(
            result,
            "RootWebArea 'Find Word Task', focused\n"
            "\t[13] paragraph ''\n"
            "\t\tStaticText 'Sem eu vivamus velit'\n"
            "\t[14] textbox ''\n"
            "\t[15] button 'Submit'\n"
            "\t[19] image ''",
        )


if __name__ == "__main__":
    unittest.main()

