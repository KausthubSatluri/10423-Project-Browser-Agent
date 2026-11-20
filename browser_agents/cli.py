from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import itertools
import json
from pathlib import Path

from .config import CONFIG_DIR, PROJECT_ROOT, load_experiment_config
from .logging_utils import read_jsonl
from .runner import canonical_episode_specs, dry_run_summary, run_experiment


ABLATION_VARIANTS = (
    "reduced_page",
    "coordinates",
    "planning",
    "self_check",
    "short_history",
)


def _variants(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def all_variant_combinations() -> list[list[str]]:
    """Return all 31 non-empty subsets in stable size/name order."""
    return [
        list(combo)
        for size in range(1, len(ABLATION_VARIANTS) + 1)
        for combo in itertools.combinations(ABLATION_VARIANTS, size)
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m browser_agents.cli",
        description="Reproducible DeepSeek + GenericAgent MiniWoB experiments",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="validate and print configuration")
    inspect_parser.add_argument(
        "--variant",
        choices=["baseline", "reduced_page", "coordinates", "planning", "self_check", "short_history"],
        default="baseline",
    )
    inspect_parser.add_argument("--combine", type=_variants)

    run = sub.add_parser("run", help="run or preview paid experiments")
    run.add_argument(
        "--variant",
        action="append",
        choices=["baseline", "reduced_page", "coordinates", "planning", "self_check", "short_history"],
        help="repeat to execute conditions sequentially",
    )
    run.add_argument(
        "--combine",
        type=_variants,
        help="comma-separated variants to combine in one condition",
    )
    run.add_argument(
        "--all-combinations",
        action="store_true",
        help="run all 31 non-empty combinations of the five ablations",
    )
    run.add_argument(
        "--include-baseline",
        action="store_true",
        help="with --all-combinations, also run the no-ablation baseline",
    )
    run.add_argument("--task")
    run.add_argument("--seed", type=int)
    run.add_argument("--limit-tasks", type=int)
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--full", action="store_true")
    run.add_argument("--max-steps", type=int)
    run.add_argument("--history-k", type=int)
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    run.add_argument("--run-id")
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--execute",
        action="store_true",
        help="required confirmation that paid API calls may be made",
    )

    analyze = sub.add_parser("analyze", help="analyze saved JSONL results")
    analyze.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    analyze.add_argument("--output-dir", type=Path)
    analyze.add_argument(
        "--task-groups",
        type=Path,
        default=CONFIG_DIR / "task_groups.csv",
        help="manual task_name,step_class CSV",
    )
    return parser


def _config_for(name: str, combined: list[str] | None = None):
    config = load_experiment_config(name, combined=combined)
    return config


def command_inspect(args) -> int:
    config = _config_for(args.variant, args.combine)
    versions = {}
    for package in ["agentlab", "browsergym-core", "browsergym-miniwob", "openai"]:
        versions[package] = importlib.metadata.version(package)
    print(
        json.dumps(
            {
                "configuration": config.to_dict(),
                "installed_versions": versions,
                "api_key_present": __import__("os").getenv(config.model.api_key_env) is not None,
                "paid_calls_will_run": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def command_run(args) -> int:
    selection_modes = sum(
        [bool(args.variant), bool(args.combine), bool(args.all_combinations)]
    )
    if selection_modes > 1:
        raise ValueError(
            "Use only one of repeated --variant, --combine, or --all-combinations"
        )
    if args.include_baseline and not args.all_combinations:
        raise ValueError("--include-baseline is only valid with --all-combinations")
    if args.task and args.limit_tasks:
        raise ValueError("Use either --task or --limit-tasks")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.seeds < 1:
        raise ValueError("--seeds must be at least 1")

    specs, benchmark = canonical_episode_specs(
        seeds=args.seeds,
        task=args.task,
        seed=args.seed,
        limit_tasks=args.limit_tasks,
        full=args.full,
    )
    if args.all_combinations:
        configs = []
        if args.include_baseline:
            configs.append(_config_for("baseline"))
        configs.extend(
            _config_for("combined", combination)
            for combination in all_variant_combinations()
        )
    elif args.combine:
        configs = [_config_for("combined", args.combine)]
    else:
        configs = [_config_for(name) for name in (args.variant or ["baseline"])]
    for config in configs:
        if args.max_steps is not None:
            config.max_steps = args.max_steps
        if args.history_k is not None:
            config.history_k = args.history_k
        config.validate(require_key=False)

    if not args.execute:
        if args.all_combinations:
            print(
                json.dumps(
                    {
                        "condition_count": len(configs),
                        "conditions": [config.name for config in configs],
                        "episodes_per_condition": len(specs),
                        "total_episodes": len(configs) * len(specs),
                        "tasks_per_condition": len({spec.task for spec in specs}),
                        "paid_calls_will_run": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(
                json.dumps(
                    [dry_run_summary(config, specs) for config in configs],
                    indent=2,
                    sort_keys=True,
                )
            )
        print("Dry run only. Add --execute to authorize paid DeepSeek calls.")
        return 0

    if args.all_combinations:
        print(
            f"Executing {len(configs)} conditions × {len(specs)} episodes "
            f"= {len(configs) * len(specs)} paid episodes."
        )

    had_errors = False
    for config in configs:
        run_dir = run_experiment(
            config,
            specs,
            benchmark,
            results_root=args.results_dir,
            concurrency=args.concurrency,
            run_id=args.run_id,
            resume=args.resume,
        )
        rows = read_jsonl(run_dir / "episodes.jsonl")
        counts = Counter(row.get("status", "unknown") for row in rows)
        print(
            f"Saved {config.name} results to {run_dir} "
            f"(completed={counts['completed']}, failed={counts['failed']}, "
            f"errored={counts['errored']})"
        )
        for row in rows:
            if row.get("status") == "errored":
                had_errors = True
                print(
                    f"ERROR {row.get('task')} seed={row.get('seed')}: "
                    f"{row.get('error_type')}: {row.get('error_message')}"
                )
    return 1 if had_errors else 0


def command_analyze(args) -> int:
    from .analysis import analyze_results

    output = analyze_results(
        args.results_dir,
        output_dir=args.output_dir,
        task_groups_path=args.task_groups,
    )
    print(f"Analysis written to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return command_inspect(args)
        if args.command == "run":
            return command_run(args)
        if args.command == "analyze":
            return command_analyze(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

