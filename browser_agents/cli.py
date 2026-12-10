from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import itertools
import json
from pathlib import Path
import random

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


def _add_base_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base",
        choices=["leaderboard", "baseline"],
        default="leaderboard",
        help=(
            "setup the ablations change: the leaderboard setup (default, saved under "
            "leaderboard+<ablation>) or the original AXTree-only baseline"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m browser_agents.cli",
        description="Reproducible DeepSeek + GenericAgent MiniWoB experiments",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="validate and print configuration")
    inspect_parser.add_argument(
        "--variant",
        choices=["baseline", "reduced_page", "clean_page", "coordinates", "planning", "self_check", "short_history", "native_tools", "leaderboard"],
        help="defaults to the setup chosen with --base",
    )
    inspect_parser.add_argument("--combine", type=_variants)
    _add_base_option(inspect_parser)

    run = sub.add_parser("run", help="run or preview paid experiments")
    run.add_argument(
        "--variant",
        action="append",
        choices=["baseline", "reduced_page", "clean_page", "coordinates", "planning", "self_check", "short_history", "native_tools", "leaderboard"],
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
        help="with --all-combinations, also run the --base setup with no ablations",
    )
    _add_base_option(run)
    run.add_argument("--task")
    run.add_argument("--seed", type=int)
    run.add_argument("--limit-tasks", type=int)
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--full", action="store_true")
    run.add_argument(
        "--sample",
        type=int,
        help="run N episodes drawn at random from the canonical full set (fixed by --sample-seed)",
    )
    run.add_argument("--sample-seed", type=int, default=0)
    run.add_argument("--max-steps", type=int)
    run.add_argument("--history-k", type=int)
    run.add_argument(
        "--thinking",
        action="store_true",
        help="enable DeepSeek thinking mode (results saved under <name>+thinking)",
    )
    run.add_argument(
        "--no-example",
        action="store_true",
        help="drop the 'Concrete Example' section from every prompt (saved under <name>+no_example)",
    )
    run.add_argument(
        "--think-history",
        action="store_true",
        help="show the model's past reasoning in the history (saved under <name>+think_history)",
    )
    run.add_argument(
        "--change-note",
        nargs="?",
        const="history",
        choices=["history", "prominent"],
        help=(
            "tell the model when actions leave the page text unchanged: 'history' (default) "
            "notes each one in the history (saved under <name>+change_note); 'prominent' "
            "puts a counted note under the goal (saved under <name>+change_note_prominent)"
        ),
    )
    run.add_argument(
        "--pointer",
        action="store_true",
        help=(
            "show where the mouse is and whether a button is held "
            "(saved under <name>+pointer)"
        ),
    )
    run.add_argument(
        "--positions",
        choices=["boxes", "shapes"],
        help=(
            "show where elements are, in mouse_* units, without changing the action "
            "list; 'shapes' also lists the shapes inside SVGs (saved under "
            "<name>+positions_<choice>)"
        ),
    )
    run.add_argument(
        "--page-state",
        action="store_true",
        help=(
            "show the selected text and scroll positions, which the HTML and AXTree "
            "leave out (saved under <name>+page_state)"
        ),
    )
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


def _config_for(
    name: str, combined: list[str] | None = None, base: str = "leaderboard"
):
    """Load a condition, adding the leaderboard setup under any ablation."""
    requested = list(combined or [name])
    if "leaderboard" in requested or (
        base == "leaderboard" and set(requested) & set(ABLATION_VARIANTS)
    ):
        # The base goes first, so every ablation's settings are applied on top.
        requested = ["leaderboard"] + [v for v in requested if v != "leaderboard"]
    if len(requested) == 1:
        return load_experiment_config(requested[0])
    return load_experiment_config("combined", combined=requested)


def command_inspect(args) -> int:
    config = _config_for(args.variant or args.base, args.combine, args.base)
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
    if args.sample is not None and (args.task or args.limit_tasks or args.seed is not None):
        raise ValueError("--sample draws from the full set; do not combine it with --task, --seed or --limit-tasks")

    specs, benchmark = canonical_episode_specs(
        seeds=args.seeds,
        task=args.task,
        seed=args.seed,
        limit_tasks=args.limit_tasks,
        full=args.full or args.sample is not None,
    )
    if args.sample is not None:
        if not 1 <= args.sample <= len(specs):
            raise ValueError(f"--sample must be between 1 and {len(specs)}")
        chosen = set(random.Random(args.sample_seed).sample(range(len(specs)), args.sample))
        # Keep canonical order so runs line up with full-run results.
        specs = [spec for index, spec in enumerate(specs) if index in chosen]
    if args.all_combinations:
        configs = []
        if args.include_baseline:
            configs.append(_config_for(args.base))
        configs.extend(
            _config_for("combined", combination, args.base)
            for combination in all_variant_combinations()
        )
    elif args.combine:
        configs = [_config_for("combined", args.combine, args.base)]
    else:
        configs = [
            _config_for(name, base=args.base) for name in (args.variant or [args.base])
        ]
    for config in configs:
        if args.max_steps is not None:
            config.max_steps = args.max_steps
        if args.history_k is not None:
            config.history_k = args.history_k
        if args.thinking:
            config.model.thinking = "enabled"
            # Thinking text counts toward max_tokens; 2048 would cut it off.
            config.model.max_output_tokens = 16_384
            config.name += "+thinking"
        if args.no_example:
            config.use_concrete_example = False
            config.name += "+no_example"
        if args.think_history:
            config.use_think_history = True
            config.name += "+think_history"
        if args.change_note:
            config.change_note = args.change_note
            config.name += "+change_note" if args.change_note == "history" else "+change_note_prominent"
        if args.page_state:
            config.show_page_state = True
            config.name += "+page_state"
        if args.positions:
            config.show_positions = args.positions
            config.name += f"+positions_{args.positions}"
        if args.pointer:
            config.show_pointer = True
            config.name += "+pointer"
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

