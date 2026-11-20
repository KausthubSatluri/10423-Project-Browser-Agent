import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from browser_agents.config import load_experiment_config
from browser_agents.cli import all_variant_combinations


class ConfigTests(unittest.TestCase):
    def test_env_configuration_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "DEEPSEEK_MODEL=test-model\nDEEPSEEK_BASE_URL=https://example.invalid\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                config = load_experiment_config("baseline", env_file=env_file)
                self.assertEqual(config.model.model, "test-model")
                self.assertEqual(config.model.base_url, "https://example.invalid")
                self.assertFalse(config.use_html)

    def test_combined_variants(self):
        config = load_experiment_config(
            "combined", combined=["reduced_page", "short_history"], env_file=None
        )
        self.assertEqual(config.variants, ["reduced_page", "short_history"])
        self.assertEqual(config.history_k, 3)

    def test_all_ablation_combinations(self):
        combinations = all_variant_combinations()
        self.assertEqual(len(combinations), 31)
        self.assertEqual(len({tuple(combo) for combo in combinations}), 31)
        self.assertEqual([len(combo) for combo in combinations].count(1), 5)
        self.assertEqual([len(combo) for combo in combinations].count(2), 10)
        self.assertEqual([len(combo) for combo in combinations].count(3), 10)
        self.assertEqual([len(combo) for combo in combinations].count(4), 5)
        self.assertEqual([len(combo) for combo in combinations].count(5), 1)


if __name__ == "__main__":
    unittest.main()

