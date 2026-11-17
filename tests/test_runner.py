import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from browsergym.experiments.benchmark.configs import DEFAULT_BENCHMARKS

from browser_agents.config import load_experiment_config
from browser_agents.runner import EpisodeSpec, canonical_episode_specs, run_experiment


class RunnerTests(unittest.TestCase):
    def test_full_specs_are_625_unique_pairs(self):
        specs, _ = canonical_episode_specs(seeds=5, full=True)
        self.assertEqual(len(specs), 625)
        self.assertEqual(len({spec.key for spec in specs}), 625)

    def test_resume_does_not_duplicate(self):
        config = load_experiment_config("baseline", env_file=None)
        benchmark = DEFAULT_BENCHMARKS["miniwob"](n_repeats=1)
        spec = EpisodeSpec("miniwob.click-button", 0)

        def fake_episode(spec, config, benchmark, run_id, step_writer, artifacts_dir):
            return {
                "episode_id": "one",
                "episode_key": spec.key,
                "experiment": config.name,
                "task": spec.task,
                "seed": spec.seed,
                "status": "completed",
                "success": True,
            }

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DEEPSEEK_API_KEY": "test"}
        ), patch("browser_agents.runner.run_episode", side_effect=fake_episode) as mocked:
            root = Path(directory)
            run_experiment(
                config, [spec], benchmark, results_root=root, run_id="fixed", resume=False
            )
            run_experiment(
                config, [spec], benchmark, results_root=root, run_id="fixed", resume=True
            )
            self.assertEqual(mocked.call_count, 1)
            lines = (root / "baseline" / "fixed" / "episodes.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()

