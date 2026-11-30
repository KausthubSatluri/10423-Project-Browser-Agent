from __future__ import annotations

import csv
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_mpl_cache = Path(tempfile.gettempdir()) / "browser-agents-matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .logging_utils import read_jsonl, write_csv


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "completed"]
    failed = [row for row in rows if row.get("status") == "failed"]
    errored = [row for row in rows if row.get("status") == "errored"]
    evaluated = completed + failed
    successes = sum(bool(row.get("success")) for row in evaluated)
    n = len(evaluated)
    rate = successes / n if n else float("nan")
    standard_error = math.sqrt(rate * (1 - rate) / n) if n else float("nan")
    low, high = wilson_interval(successes, n)
    steps = [int(row.get("steps", 0)) for row in evaluated]
    total_cost = sum(float(row.get("estimated_cost_usd", 0) or 0) for row in rows)
    return {
        "total_records": len(rows),
        "completed": len(completed),
        "failed": len(failed),
        "errored": len(errored),
        "evaluated": n,
        "successes": successes,
        "success_rate": rate,
        "success_standard_error": standard_error,
        "success_ci95_low": low,
        "success_ci95_high": high,
        "mean_steps": statistics.fmean(steps) if steps else float("nan"),
        "median_steps": statistics.median(steps) if steps else float("nan"),
        "mean_input_tokens": statistics.fmean(
            float(row.get("input_tokens", 0) or 0) for row in rows
        )
        if rows
        else float("nan"),
        "mean_output_tokens": statistics.fmean(
            float(row.get("output_tokens", 0) or 0) for row in rows
        )
        if rows
        else float("nan"),
        "total_estimated_cost_usd": total_cost,
        "cost_per_success_usd": total_cost / successes if successes else float("nan"),
    }


def paired_comparison(
    baseline: list[dict[str, Any]], variation: list[dict[str, Any]]
) -> dict[str, Any]:
    def latest(rows):
        return {
            (row["task"], int(row["seed"])): row
            for row in rows
            if row.get("status") in {"completed", "failed"}
        }

    left, right = latest(baseline), latest(variation)
    keys = sorted(set(left) & set(right))
    differences = [
        float(bool(right[key].get("success"))) - float(bool(left[key].get("success")))
        for key in keys
    ]
    mean_diff = statistics.fmean(differences) if differences else float("nan")
    se = (
        statistics.stdev(differences) / math.sqrt(len(differences))
        if len(differences) > 1
        else float("nan")
    )
    return {
        "paired_episodes": len(keys),
        "absolute_change_percentage_points": mean_diff * 100,
        "paired_standard_error_percentage_points": se * 100,
        "paired_ci95_low_percentage_points": (mean_diff - 1.96 * se) * 100,
        "paired_ci95_high_percentage_points": (mean_diff + 1.96 * se) * 100,
    }


def reference_experiment(experiment: str) -> str:
    """The run an experiment is paired with: the setup it was built on."""
    return "leaderboard" if experiment.startswith("leaderboard+") else "baseline"


def _load_task_groups(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    groups = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if row.get("task_name") and row.get("step_class") in {"single-step", "multi-step"}:
                groups[row["task_name"]] = row["step_class"]
    return groups


def _plot_summaries(summary_rows: list[dict[str, Any]], output: Path) -> None:
    if not summary_rows:
        return
    names = [row["experiment"] for row in summary_rows]
    rates = [100 * row["success_rate"] for row in summary_rows]
    lower = [100 * (row["success_rate"] - row["success_ci95_low"]) for row in summary_rows]
    upper = [100 * (row["success_ci95_high"] - row["success_rate"]) for row in summary_rows]
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.4), 4.5))
    ax.bar(names, rates, yerr=[lower, upper], capsize=4)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output / "success_rates.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for row in summary_rows:
        ax.scatter(row["total_estimated_cost_usd"], 100 * row["success_rate"], s=60)
        ax.annotate(row["experiment"], (row["total_estimated_cost_usd"], 100 * row["success_rate"]))
    ax.set_xlabel("Total estimated API cost (USD)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(output / "cost_vs_success.png", dpi=160)
    plt.close(fig)


def analyze_results(
    results_dir: Path,
    *,
    output_dir: Path | None = None,
    task_groups_path: Path | None = None,
) -> Path:
    episode_files = sorted(results_dir.glob("**/episodes.jsonl"))
    if not episode_files:
        raise ValueError(f"No episodes.jsonl files found under {results_dir}")
    rows = []
    for path in episode_files:
        for row in read_jsonl(path):
            row = dict(row)
            row["source_file"] = str(path)
            rows.append(row)
    output = output_dir or results_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)

    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_experiment[row.get("experiment", "unknown")].append(row)

    summary_rows = []
    for experiment, experiment_rows in sorted(by_experiment.items()):
        summary_rows.append({"experiment": experiment} | summarize_episodes(experiment_rows))
    write_csv(output / "experiment_metrics.csv", summary_rows)

    comparison_rows = []
    for experiment, experiment_rows in sorted(by_experiment.items()):
        if experiment == "baseline":
            continue
        reference = reference_experiment(experiment)
        comparison_rows.append(
            {"experiment": experiment, "compared_with": reference}
            | paired_comparison(by_experiment.get(reference, []), experiment_rows)
            | summarize_episodes(experiment_rows)
        )
    write_csv(output / "comparison.csv", comparison_rows)

    per_task = []
    for experiment, experiment_rows in sorted(by_experiment.items()):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in experiment_rows:
            grouped[row["task"]].append(row)
        for task, task_rows in sorted(grouped.items()):
            per_task.append(
                {"experiment": experiment, "task": task} | summarize_episodes(task_rows)
            )
    write_csv(output / "per_task.csv", per_task)

    per_seed = []
    for experiment, experiment_rows in sorted(by_experiment.items()):
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in experiment_rows:
            grouped[int(row["seed"])].append(row)
        for seed, seed_rows in sorted(grouped.items()):
            per_seed.append(
                {"experiment": experiment, "seed": seed} | summarize_episodes(seed_rows)
            )
    write_csv(output / "per_seed.csv", per_seed)

    task_groups = _load_task_groups(task_groups_path)
    per_step_class = []
    for experiment, experiment_rows in sorted(by_experiment.items()):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in experiment_rows:
            grouped[task_groups.get(row["task"], "unknown")].append(row)
        for group, group_rows in sorted(grouped.items()):
            per_step_class.append(
                {"experiment": experiment, "step_class": group}
                | summarize_episodes(group_rows)
            )
    write_csv(output / "by_step_class.csv", per_step_class)

    label_counts = Counter()
    for labels_path in results_dir.glob("**/failure_labels.csv"):
        with labels_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(line for line in handle if not line.startswith("#")):
                if row.get("category"):
                    label_counts[row["category"]] += 1
    write_csv(
        output / "manual_failure_categories.csv",
        [{"category": key, "count": value} for key, value in sorted(label_counts.items())],
    )
    _plot_summaries(summary_rows, output)

    lines = [
        "# Browser-agent experiment summary",
        "",
        "Infrastructure errors are reported separately and excluded from the success-rate denominator.",
        "Paired comparisons use the latest record for each experiment/task/seed key.",
        "Task step classes are never inferred; unlabeled tasks remain `unknown`.",
        "",
        "| Experiment | Completed | Failed | Errored | Success rate | 95% CI | Cost (USD) | Cost/success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['experiment']} | {row['completed']} | {row['failed']} | {row['errored']} | "
            f"{100 * row['success_rate']:.1f}% | "
            f"[{100 * row['success_ci95_low']:.1f}%, {100 * row['success_ci95_high']:.1f}%] | "
            f"{row['total_estimated_cost_usd']:.4f} | {row['cost_per_success_usd']:.4f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "analysis.json").write_text(
        json.dumps({"experiments": summary_rows, "comparisons": comparison_rows}, indent=2),
        encoding="utf-8",
    )
    return output

