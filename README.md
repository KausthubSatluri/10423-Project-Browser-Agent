# What Makes a Browser Agent Work?

This repository implements a reproducible BrowserGym/AgentLab research harness for studying how browser-agent design changes affect a fixed, low-cost model. The agent is AgentLab 0.4.2's `GenericAgent`, backed by DeepSeek's OpenAI-compatible API and evaluated on BrowserGym's canonical 125-task MiniWoB++ benchmark.

No training or fine-tuning is performed. The controlled variables are observations, action grounding, planning, review, and interaction history.

## Setup

Python 3.11 or 3.12 is required. The repository already contains the pinned MiniWoB++ assets in `miniwob/`.

```bash
python3 setup_env.py
source .venv/bin/activate
```

Add the following to `.env` (never commit it):

```dotenv
DEEPSEEK_API_KEY=...
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Optional reproducibility overrides are `DEEPSEEK_MODEL_VERSION`, `DEEPSEEK_INPUT_PRICE_PER_MILLION`, `DEEPSEEK_CACHED_INPUT_PRICE_PER_MILLION`, and `DEEPSEEK_OUTPUT_PRICE_PER_MILLION`.

The current default snapshot uses `deepseek-flash`, configured as `DeepSeek-V4.1-Flash-1017`, with a 1M context limit. Thinking is explicitly disabled with `extra_body={"thinking":{"type":"disabled"}}`, temperature is zero, streaming is off, and calls have bounded exponential-backoff retries. The defaults use the conservative peak/cache-miss prices published on 2026-11-15: $0.30/M uncached input tokens, $0.006/M cached input tokens, and $1.20/M output tokens. Every run saves these values; update or override them when prices or aliases change. See the official [DeepSeek API setup](https://api-docs.deepseek.com/en/), [thinking-mode documentation](https://api-docs.deepseek.com/guides/thinking_mode/), and [pricing](https://api-docs.deepseek.com/quick_start/pricing/).

## Leaderboard baseline (default)

The ablations are applied to the `leaderboard` setup, which replicates the BrowserGym leaderboard's GenericAgent for a text-only model: AgentLab's `FLAGS_GPT_4o` preset, pruned HTML plus AXTree, the official `miniwob_all` action set, temperature 0.1, thinking disabled, and at most 10 steps. The saved run in `experiment_results/leaderboard_2026-11-24` scored 70.2% (439/625).

`--variant planning` therefore runs `leaderboard+planning` and saves it under `results/leaderboard+planning/`. The same applies to the other ablations, `--combine` and `--all-combinations`. Pass `--base baseline` to use the original AXTree-only baseline below instead.

## Original AXTree-only baseline

The baseline preserves GenericAgent's prompt builder, action parser, retry behavior, action/reasoning history, and observation preprocessing. It uses:

- a full accessibility tree, focused-element information, action errors, and action/reasoning history;
- no HTML, screenshot, or set-of-marks input;
- BrowserGym bid-based high-level actions, one action per decision;
- GenericAgent's ordinary per-step reasoning, without memory, a separate plan, or review call;
- a 40,000-token prompt budget and a maximum of 10 browser steps.

AgentLab 0.4.2's `GenericAgentArgs.set_benchmark()` forcibly turns HTML on for MiniWoB. This project explicitly reapplies `use_html=False` after benchmark configuration, so `baseline` is genuinely AXTree-only. It also uses a local GPT-4 `tiktoken` encoding as a deterministic prompt-budget estimate because AgentLab otherwise tries to download a tokenizer for the DeepSeek alias. Provider-reported usage remains authoritative in result logs.

## Controlled variations

| Name | Only intended change |
|---|---|
| `reduced_page` | Strict page display. BrowserGym first removes hidden nodes, then a deterministic reducer keeps only actionable AXTree nodes (by node role or BrowserGym's `clickable` tag), their bids, ancestors, direct text, and the nearest label-like sibling on each side (including `LabelText` and its text). Page text that is not attached to a control is removed. A page with no actionable node is passed through unchanged. Character and prompt-token savings are logged. |
| `clean_page` | Page display without information loss. The full baseline AXTree (same BrowserGym flags, no visibility filter, no extra tags) minus redundant lines only: `InlineTextBox`/`LineBreak` nodes, empty `StaticText`, and `StaticText` that repeats its parent's name. Every node with a bid and all page text are kept. Savings are logged. |
| `coordinates` | Replaces bid actions with BrowserGym's coordinate subset and adds real AXTree center coordinates and visibility/clickability tags. It remains text-only. |
| `planning` | Makes one separately metered model call at episode start, stores the returned plan, and includes it in later GenericAgent action prompts. |
| `self_check` | Makes a second separately metered call after every proposed action. The reviewer sees the goal, current observation, and proposal and must accept or return a validated replacement. |
| `short_history` | Retains the current goal/page plus the most recent `K` completed action/reasoning/error-history steps (`K=3` by default). |

On the leaderboard baseline:

- `reduced_page` reduces **both** the HTML and the AXTree, because the prompt shows both. A view with no actionable element is passed through unchanged. In a check of one seed per task, 6 of 125 pages had controls only in the HTML, so their AXTree was not reduced.
- `coordinates` keeps the official `miniwob_all` actions except `click` and `fill`, which need bids. It does not use BrowserGym's `coord` subset, which would add actions the leaderboard agent does not have (such as `mouse_drag_and_drop`). Centers are added to the HTML and AXTree, and AgentLab's instructions to use bids are replaced. (With `--base baseline`, it still uses the `coord` subset.)
- `coordinates` also divides element positions by the page's `devicePixelRatio`. Without this, positions are doubled on Retina Macs and clicks miss. The ratio is saved with each episode.
- The `planning` and `self_check` calls see the HTML as well as the AXTree, like the main call.
- `short_history` keeps past actions only, because the leaderboard preset does not show past reasoning.

Variants can also be composed with `--combine`, but the code does not label any combination as “best.” That choice belongs to the observed paired results.

## CLI

All `run` commands are dry runs unless `--execute` is present. Dry runs do not construct a model client or launch a browser.

Inspect the resolved configuration:

```bash
python -m browser_agents.cli inspect
python -m browser_agents.cli inspect --variant coordinates
```

Run one real MiniWoB++ episode after explicitly authorizing paid calls:

```bash
python -m browser_agents.cli run \
  --variant baseline \
  --task miniwob.click-button \
  --seed 0 \
  --execute
```

Run a five-task smoke evaluation with five canonical seeds per task:

```bash
python -m browser_agents.cli run \
  --variant baseline \
  --limit-tasks 5 \
  --seeds 5 \
  --execute
```

Run the complete 625-episode baseline:

```bash
python -m browser_agents.cli run --variant leaderboard --full --seeds 5 --execute
```

Run each ablation on the leaderboard baseline (separate commands, so they can be split between people):

```bash
python -m browser_agents.cli run --variant reduced_page --full --seeds 5 --execute
python -m browser_agents.cli run --variant coordinates --full --seeds 5 --execute
python -m browser_agents.cli run --variant planning --full --seeds 5 --execute
python -m browser_agents.cli run --variant self_check --full --seeds 5 --execute
python -m browser_agents.cli run --variant short_history --history-k 3 --full --seeds 5 --execute
```

Execute multiple independent conditions sequentially using identical task/seed pairs:

```bash
python -m browser_agents.cli run \
  --variant leaderboard \
  --variant reduced_page \
  --variant short_history \
  --limit-tasks 5 --seeds 5 --execute
```

Compose selected changes into one condition:

```bash
python -m browser_agents.cli run \
  --combine reduced_page,planning,short_history \
  --history-k 3 --limit-tasks 5 --seeds 5 --execute
```

Preview all 31 non-empty combinations of the five ablations:

```bash
python -m browser_agents.cli run \
  --all-combinations \
  --limit-tasks 5 --seeds 5
```

Add `--include-baseline` to include the `--base` setup with no ablations, making
32 conditions. Add `--execute` only after inspecting the dry-run episode count.
For the full benchmark, 31 combinations require 19,375 episodes; including the
baseline requires 20,000 episodes. Conditions run sequentially, while
`--concurrency` controls parallel episodes within each condition.

Concurrency defaults to one. Increase it deliberately with `--concurrency N`. To resume without duplicating task/seed records, supply the original ID and `--resume`:

```bash
python -m browser_agents.cli run \
  --variant baseline --full --seeds 5 \
  --run-id 20261115T120000Z-abcd1234 --resume --execute
```

Completed and ordinary failed episodes are skipped during resumption. Episodes
that ended in infrastructure errors, such as insufficient API balance or a
network failure, are retried after their stale error summary is removed.

The task list comes from the installed `DEFAULT_BENCHMARKS["miniwob"]`, not Gym registration order. Seeds use its fixed `RandomState(42)` design and the intended 32-bit range. BrowserGym 0.14.3 writes `SEED_MAX = 2 ^ 32` (XOR, yielding 34), which can duplicate seeds within a task; this harness corrects that typo to `2**32`, saves the exact pairs, and uses them unchanged across conditions. The benchmark contains 125 tasks and uses `max_steps=10`. An explicit `--seed` overrides generated seeds for selected tasks.

## Results and analysis

Runs are never overwritten:

```text
results/<experiment>/<run-id>/
├── run_config.json
├── episodes.jsonl
├── episodes.csv
├── steps.jsonl
├── failure_labels.csv
└── artifacts/
```

Episode logs contain configuration, task/seed, model identity, outcome, step/call counts, tokens, estimated cost, actions, errors, timing, and termination reason. Step traces contain complete GenericAgent message discussions, planning/review discussions, first-pass/final actions, browser feedback, and per-call statistics. `run_config.json` records Python/package versions, Git revisions, model/pricing configuration, and the complete task/seed list without secrets.

Analyze all saved runs:

```bash
python -m browser_agents.cli analyze --results-dir results/
```

Each `leaderboard+...` run is paired with `leaderboard`, and every other run with `baseline`; `comparison.csv` names the reference in `compared_with`. The reference run must be inside `--results-dir`, so put a `leaderboard` run in `results/leaderboard/<run-id>/` first.

This produces overall/task/seed metrics, Wilson 95% intervals, paired percentage-point comparisons, token/cost metrics, CSVs, Markdown, and success/cost plots. Infrastructure errors are reported separately and excluded from the success-rate denominator. Cost per success is total estimated API cost divided by successful episodes.

Task-level single-step/multi-step labels are not safely inferable. Add manual labels to `configs/task_groups.csv`; unlabelled tasks remain `unknown`. Likewise, populate each run's `failure_labels.csv` using one of the documented categories. The analyzer summarizes these manual labels and never pretends they were reliably inferred.

The custom JSONL traces are not native AgentLab experiment directories, so AgentLab XRay cannot open them directly. XRay support would require a parallel AgentLab `ExpArgs` artifact exporter; for now inspect `steps.jsonl` or the generated analysis files.

## Tests

No test makes a paid API request:

```bash
python -m unittest discover -v
```

The suite covers `.env` loading, mocked DeepSeek calls and cost tracking, observation reduction, coordinate validation, persistent plans, review acceptance/revision, history truncation, episode reset, metrics, cost accounting, plots, and duplicate-free resumption.

A local no-API integration smoke test was also run through real headless Chromium, BrowserGym, and vendored MiniWoB++ using AgentLab's built-in test model. It completed `miniwob.click-test` with reward `1.0`.

## Project layout

```text
browser_agents/
    config.py             configuration and environment loading
    deepseek_backend.py   AgentLab-compatible DeepSeek adapter
    agent.py              GenericAgent subclass and controlled harness logic
    observations.py       deterministic reduced-page representation
    actions.py            action and coordinate validation
    runner.py             canonical benchmark selection and resumable execution
    logging_utils.py      JSONL/CSV and reproducibility metadata
    analysis.py           metrics, paired comparisons, tables, and plots
    cli.py                user-facing commands
configs/                  baseline and ablation configuration overlays
tests/                    no-cost unit tests
```

## Page-display checks without API calls

`scripts/audit_reduced.py` resets every canonical task/seed pair in a real browser (no model calls) and compares the baseline, `reduced_page` and `clean_page` observations: token counts, controls removed, page text removed, and goal-quoted strings that disappear. `scripts/smoke_no_api.py` runs the real runner end to end with a stub model that always answers `noop()`, then runs the analyzer. Both point Playwright at a system Chrome; edit the path if yours differs.

`scripts/run_midway.sh` runs the page-display and action experiments in stages (`check`, `smoke`, `subset`, `full`, `analyze`). Smoke and subset runs go to `results_smoke/` and `results_subset/` so they never mix into the full-run analysis.

## Before the first paid experiment

1. Run `python -m browser_agents.cli inspect` and verify the resolved model/version and pricing snapshot.
2. Confirm the DeepSeek account has credit and the API key is correct.
3. Run exactly one episode first and inspect `episodes.jsonl` and `steps.jsonl`.
4. Only then scale to a small subset, preferably with `--concurrency 1`.
5. Do not launch all configurations until the baseline traces and costs look correct.
