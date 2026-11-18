import unittest

from browser_agents.runner import normalize_bboxes


class NormalizeBboxesTests(unittest.TestCase):
    def test_retina_boxes_are_converted_to_css_pixels(self):
        obs = {"extra_element_properties": {"16": {"bbox": [200, 250, 26, 36]}, "9": {"bbox": None}}}
        normalize_bboxes(obs, 2.0)
        self.assertEqual(obs["extra_element_properties"]["16"]["bbox"], [100, 125, 13, 18])
        self.assertIsNone(obs["extra_element_properties"]["9"]["bbox"])

    def test_standard_display_is_unchanged(self):
        obs = {"extra_element_properties": {"16": {"bbox": [200, 250, 26, 36]}}}
        normalize_bboxes(obs, 1.0)
        self.assertEqual(obs["extra_element_properties"]["16"]["bbox"], [200, 250, 26, 36])


if __name__ == "__main__":
    unittest.main()
