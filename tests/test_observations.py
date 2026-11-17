import unittest

from browser_agents.observations import filter_interactive_axtree, prompt_reduction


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


if __name__ == "__main__":
    unittest.main()

