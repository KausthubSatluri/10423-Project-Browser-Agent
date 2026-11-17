import json
import math
import tempfile
import unittest
from pathlib import Path

from browser_agents.analysis import analyze_results, paired_comparison, summarize_episodes


def row(experiment, task, seed, success, status=None, cost=0.1):
    return {
        "experiment": experiment,
        "task": task,
        "seed": seed,
        "success": success,
        "status": status or ("completed" if success else "failed"),
        "steps": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "estimated_cost_usd": cost,
    }


class AnalysisTests(unittest.TestCase):
    def test_metrics_and_cost(self):
        rows = [row("baseline", "a", 0, True), row("baseline", "b", 0, False)]
        rows.append(row("baseline", "c", 0, False, status="errored"))
        summary = summarize_episodes(rows)
        self.assertEqual(summary["evaluated"], 2)
        self.assertEqual(summary["errored"], 1)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertAlmostEqual(summary["cost_per_success_usd"], 0.3)

    def test_paired_comparison(self):
        baseline = [row("baseline", "a", 0, False), row("baseline", "b", 0, True)]
        variation = [row("planning", "a", 0, True), row("planning", "b", 0, True)]
        result = paired_comparison(baseline, variation)
        self.assertEqual(result["paired_episodes"], 2)
        self.assertEqual(result["absolute_change_percentage_points"], 50)

    def test_analysis_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "baseline" / "run"
            run.mkdir(parents=True)
            rows = [row("baseline", "a", 0, True)]
            (run / "episodes.jsonl").write_text(
                "\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8"
            )
            output = analyze_results(root)
            self.assertTrue((output / "summary.md").exists())
            self.assertTrue((output / "success_rates.png").exists())
            self.assertTrue((output / "per_task.csv").exists())


if __name__ == "__main__":
    unittest.main()

