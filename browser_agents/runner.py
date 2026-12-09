from __future__ import annotations

import concurrent.futures
import json
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from browsergym.experiments.benchmark.configs import DEFAULT_BENCHMARKS
from browsergym.experiments.loop import EnvArgs

from .agent import make_agent
from .config import ExperimentConfig, PROJECT_ROOT, ensure_miniwob_url
from .logging_utils import (
    JsonlWriter,
    read_jsonl,
    reproducibility_metadata,
    to_jsonable,
    write_csv,
)
from .page_state import read_page_state
from .pointer import Pointer
from .positions import read_positions


@dataclass(frozen=True)
class EpisodeSpec:
    task: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.task}::{self.seed}"


def canonical_episode_specs(
    *,
    seeds: int = 5,
    task: str | None = None,
    seed: int | None = None,
    limit_tasks: int | None = None,
    full: bool = False,
) -> tuple[list[EpisodeSpec], Any]:
    """Return the installed BrowserGym canonical MiniWoB task/seed pairs."""
    benchmark = DEFAULT_BENCHMARKS["miniwob"](n_repeats=seeds)
    all_tasks = list(dict.fromkeys(env.task_name for env in benchmark.env_args_list))
    if task:
        if task not in all_tasks:
            raise ValueError(f"Unknown MiniWoB task: {task}")
        selected_tasks = [task]
    elif full:
        selected_tasks = all_tasks
    else:
        selected_tasks = all_tasks[: limit_tasks or 2]

    if seed is not None:
        specs = [EpisodeSpec(name, seed) for name in selected_tasks]
    else:
        # BrowserGym 0.14.3 intends a 32-bit seed range but defines SEED_MAX
        # with XOR (`2 ^ 32`), collapsing it to 34 and sometimes producing
        # duplicate seeds within a task. Reproduce its fixed RNG=42 design with
        # the intended 2**32 range so "five seeds" means five task/seed pairs.
        rng = np.random.RandomState(42)
        generated = {
            name: [int(value) for value in rng.randint(0, 2**32, size=seeds)]
            for name in all_tasks
        }
        specs = [
            EpisodeSpec(name, task_seed)
            for name in selected_tasks
            for task_seed in generated[name]
        ]
    return specs, benchmark


def _message_calls(messages: Any) -> int:
    try:
        return sum(1 for message in messages if message.get("role") == "assistant")
    except Exception:
        return 0


def _sum_stat(steps: list[dict[str, Any]], *names: str) -> float:
    return sum(float(step.get("stats", {}).get(name, 0) or 0) for step in steps for name in names)


def normalize_bboxes(raw_obs: dict[str, Any], device_pixel_ratio: float) -> dict[str, Any]:
    """Convert element boxes from device pixels to CSS pixels.

    Chromium's DOM snapshot reports layout bounds in device pixels, so on a
    HiDPI display (e.g. a Retina Mac, devicePixelRatio=2) every AXTree
    ``center`` would be twice what ``mouse_click`` expects and coordinate
    clicks would miss. Dividing by the page's devicePixelRatio makes the
    coordinates identical across machines. A no-op when the ratio is 1.
    """
    if not device_pixel_ratio or device_pixel_ratio == 1:
        return raw_obs
    for props in (raw_obs.get("extra_element_properties") or {}).values():
        bbox = props.get("bbox") if isinstance(props, dict) else None
        if bbox:
            props["bbox"] = [value / device_pixel_ratio for value in bbox]
    return raw_obs


def _device_pixel_ratio(env: Any) -> float:
    try:
        return float(env.unwrapped.page.evaluate("window.devicePixelRatio") or 1.0)
    except Exception:  # noqa: BLE001 - never fail an episode over this
        return 1.0


def run_episode(
    spec: EpisodeSpec,
    config: ExperimentConfig,
    benchmark,
    run_id: str,
    step_writer: JsonlWriter,
    artifacts_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    episode_id = f"{run_id}:{spec.task}:{spec.seed}"
    steps: list[dict[str, Any]] = []
    env = None
    status = "errored"
    success = False
    termination_reason = "infrastructure_error"
    error_type = error_message = None
    total_reward = 0.0
    parser_failures = 0
    browser_errors = 0
    # Only coordinates and --positions show element positions, so only they read the ratio.
    device_pixel_ratio = None

    try:
        device_pixel_ratio = 1.0
        agent = make_agent(config, benchmark=benchmark)
        agent.reset(seed=spec.seed)
        env_args = EnvArgs(
            task_name=spec.task,
            task_seed=spec.seed,
            max_steps=config.max_steps,
            headless=True,
            record_video=False,
        )
        env = env_args.make_env(
            action_mapping=agent.action_set.to_python_code,
            exp_dir=artifacts_dir,
        )
        raw_obs, reset_info = env.reset(seed=spec.seed)
        if config.has("coordinates") or config.show_positions != "off":
            device_pixel_ratio = _device_pixel_ratio(env)
            normalize_bboxes(raw_obs, device_pixel_ratio)
        if config.show_page_state:
            raw_obs["page_state"] = read_page_state(env.unwrapped.page)
        if config.show_positions != "off":
            raw_obs["positions"] = read_positions(env.unwrapped.page, config.show_positions)
        pointer = Pointer() if config.show_pointer else None
        if pointer:
            raw_obs["pointer"] = pointer.text()
        obs = agent.obs_preprocessor(raw_obs)
        terminated = truncated = False

        for step_index in range(config.max_steps):
            action_started = time.perf_counter()
            action, agent_info = agent.get_action(obs.copy())
            agent_latency = time.perf_counter() - action_started
            stats = dict(agent_info.get("stats", {}))
            parser_failures += int(stats.get("n_retry", 0) or 0)
            parser_failures += int(stats.get("planning_parser_failures", 0) or 0)
            parser_failures += int(stats.get("review_parser_failures", 0) or 0)
            extra = agent_info.get("extra_info", {})
            proposed = extra.get("proposed_action", action)
            final = extra.get("final_action", action)
            if action is None:
                if not parser_failures:
                    parser_failures = 1
                termination_reason = "action_parse_failure"
                truncated = True
                next_obs = obs
                reward = 0.0
                env_info = {}
            else:
                next_raw_obs, reward, terminated, truncated, env_info = env.step(action)
                total_reward += float(reward)
                if device_pixel_ratio is not None:
                    normalize_bboxes(next_raw_obs, device_pixel_ratio)
                if config.show_page_state:
                    next_raw_obs["page_state"] = read_page_state(env.unwrapped.page)
                if config.show_positions != "off":
                    next_raw_obs["positions"] = read_positions(
                        env.unwrapped.page, config.show_positions
                    )
                if pointer:
                    pointer.update(action, next_raw_obs.get("last_action_error") or "")
                    next_raw_obs["pointer"] = pointer.text()
                next_obs = agent.obs_preprocessor(next_raw_obs)
                if next_obs.get("last_action_error"):
                    browser_errors += 1

            model_calls = _message_calls(agent_info.get("chat_messages", []))
            model_calls += int(stats.get("planning_api_calls", 0) or 0)
            model_calls += int(stats.get("review_api_calls", 0) or 0)
            step_record = {
                "episode_id": episode_id,
                "experiment": config.name,
                "task": spec.task,
                "seed": spec.seed,
                "step": step_index,
                "prompt_messages": agent_info.get("chat_messages", []),
                "planning_messages": extra.get("planning_messages"),
                "review_messages": extra.get("review_messages"),
                "persistent_plan": extra.get("persistent_plan"),
                "proposed_action": proposed,
                "final_action": final,
                "review_accepted": extra.get("review_accepted"),
                "tool_calls": extra.get("tool_calls"),
                "tool_errors": extra.get("tool_errors"),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "browser_error": next_obs.get("last_action_error", ""),
                # Whether this action left the page text unchanged (None if no action ran).
                "page_unchanged": next_obs.get("page_unchanged") if action is not None else None,
                "change_note": extra.get("change_note"),
                # Page state after this action (None unless --page-state is on).
                "page_state": next_obs.get("page_state"),
                "task_info": env_info.get("task_info", {}),
                "model_calls": model_calls,
                "stats": stats,
                "agent_latency_seconds": agent_latency,
            }
            safe_record = to_jsonable(step_record)
            steps.append(safe_record)
            step_writer.append(safe_record)
            obs = next_obs
            if terminated or truncated or action is None:
                task_info = env_info.get("task_info", {})
                reason = task_info.get("REWARD_REASON") or task_info.get("error")
                if reason:
                    termination_reason = str(reason)
                elif terminated:
                    termination_reason = "environment_terminated"
                elif truncated:
                    termination_reason = "max_steps"
                break

        success = total_reward > 0
        status = "completed" if success else "failed"
        if success:
            termination_reason = "success"
        elif not (terminated or truncated):
            termination_reason = "max_steps"
    except Exception as exc:
        error_type = type(exc).__name__
        error_message = str(exc)
        termination_reason = "infrastructure_error"
        status = "errored"
        trace_path = artifacts_dir / f"{spec.task.replace('.', '_')}_{spec.seed}_error.txt"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    input_tokens = int(_sum_stat(steps, "input_tokens", "input_tokens_planning", "input_tokens_review"))
    output_tokens = int(_sum_stat(steps, "output_tokens", "output_tokens_planning", "output_tokens_review"))
    cost = _sum_stat(steps, "cost", "cost_planning", "cost_review")
    model_calls = sum(int(step.get("model_calls", 0)) for step in steps)
    return {
        "episode_id": episode_id,
        "episode_key": spec.key,
        "experiment": config.name,
        "variants": config.variants,
        "task": spec.task,
        "seed": spec.seed,
        "provider": config.model.provider,
        "model": config.model.model,
        "configured_model_version": config.model.model_version,
        "status": status,
        "success": success,
        "steps": len(steps),
        "model_calls": model_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost,
        "wall_time_seconds": time.perf_counter() - started,
        "actions": [step.get("final_action") for step in steps],
        "proposed_actions": [step.get("proposed_action") for step in steps],
        "parser_failures": parser_failures,
        "browser_errors": browser_errors,
        "termination_reason": termination_reason,
        "device_pixel_ratio": device_pixel_ratio,
        "error_type": error_type,
        "error_message": error_message,
        "harness_config": config.to_dict(),
    }


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def run_experiment(
    config: ExperimentConfig,
    specs: list[EpisodeSpec],
    benchmark,
    *,
    results_root: Path,
    concurrency: int = 1,
    run_id: str | None = None,
    resume: bool = False,
) -> Path:
    config.validate(require_key=True)
    ensure_miniwob_url()
    run_id = run_id or _new_run_id()
    run_dir = results_root / config.name / run_id
    if run_dir.exists() and not resume:
        raise FileExistsError(f"Run already exists; use --resume: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    episodes_path = run_dir / "episodes.jsonl"
    steps_path = run_dir / "steps.jsonl"
    existing = read_jsonl(episodes_path) if resume else []
    # Normal successes/failures are terminal. Infrastructure errors are safe to
    # retry on resume after the external problem (balance, network, browser)
    # has been fixed. Remove their stale summary first to avoid duplicates.
    terminal_existing = [
        row for row in existing if row.get("status") in {"completed", "failed"}
    ]
    if resume and len(terminal_existing) != len(existing):
        episodes_path.write_text(
            "".join(
                json.dumps(to_jsonable(row), sort_keys=True) + "\n"
                for row in terminal_existing
            ),
            encoding="utf-8",
        )
    completed_keys = {row["episode_key"] for row in terminal_existing}
    pending = [spec for spec in specs if spec.key not in completed_keys]

    # An interrupted episode may have flushed partial step traces without an
    # episode summary. Remove only those pending episode IDs before rerunning,
    # leaving all completed traces byte-for-byte represented once.
    if resume and steps_path.exists() and pending:
        pending_ids = {f"{run_id}:{spec.task}:{spec.seed}" for spec in pending}
        kept_steps = [
            row for row in read_jsonl(steps_path) if row.get("episode_id") not in pending_ids
        ]
        steps_path.write_text(
            "".join(json.dumps(to_jsonable(row), sort_keys=True) + "\n" for row in kept_steps),
            encoding="utf-8",
        )

    metadata = {
        "run_id": run_id,
        "experiment": config.name,
        "configuration": config.to_dict(),
        "requested_episode_count": len(specs),
        "pending_episode_count": len(pending),
        "canonical_pairs": [to_jsonable(spec) for spec in specs],
        "reproducibility": reproducibility_metadata(PROJECT_ROOT, PROJECT_ROOT / "miniwob"),
    }
    if config.has("native_tools"):
        from .agent import make_prompt_flags
        from .tools import build_tools

        action_set = make_prompt_flags(config).action.action_set.make_action_set()
        metadata["tools"] = build_tools(action_set)
    (run_dir / "run_config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    episode_writer = JsonlWriter(episodes_path)
    step_writer = JsonlWriter(steps_path)

    def execute(spec: EpisodeSpec) -> dict[str, Any]:
        result = run_episode(
            spec, config, benchmark, run_id, step_writer, artifacts_dir
        )
        episode_writer.append(result)
        return result

    if concurrency == 1:
        for spec in pending:
            execute(spec)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            list(executor.map(execute, pending))

    rows = read_jsonl(episodes_path)
    write_csv(run_dir / "episodes.csv", rows)
    labels = run_dir / "failure_labels.csv"
    if not labels.exists():
        labels.write_text(
            "episode_id,category,notes\n"
            "# Categories: Wrong element selected; Wrong text entered; Invalid action or parsing failure; Premature termination; Repetitive action loop; Other / unknown\n",
            encoding="utf-8",
        )
    return run_dir


def dry_run_summary(config: ExperimentConfig, specs: Iterable[EpisodeSpec]) -> dict[str, Any]:
    specs = list(specs)
    return {
        "experiment": config.name,
        "variants": config.variants,
        "episodes": len(specs),
        "tasks": len({spec.task for spec in specs}),
        "task_seed_pairs": [to_jsonable(spec) for spec in specs[:10]],
        "configuration": config.to_dict(),
        "paid_calls_will_run": False,
    }

