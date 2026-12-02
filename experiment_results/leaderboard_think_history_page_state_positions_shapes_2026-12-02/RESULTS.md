# Combination: positions + page state + reasoning history (MiniWoB++, 2026-12-02)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with three
options turned on together:

- `--positions shapes`: element boxes, measured SVG shapes and a short guide (see
  `experiment_results/leaderboard_positions_shapes_2026-12-01/RESULTS.md`).
- `--page-state`: scroll positions and selected text in the observation.
- `--think-history`: the model's earlier reasoning is kept in the history.

The model, the `miniwob_all` action list, temperature and the 10-step limit are unchanged. Code
at `1a17f20` (no local changes). 125 tasks × 5 seeds = 625 episodes, concurrency 1, same five
development seeds as every other full run.

Reproduce: `python -m browser_agents.cli run --variant leaderboard --positions shapes --page-state --think-history --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | Positions alone | **Positions + page state + reasoning history** |
|---|---:|---:|---:|
| Success | 70.2% (439) | 80.6% (504) | **84.6% (529)** |
| Success, full credit only (raw score 1) | 69.9% (437) | 77.6% (485) | **80.3% (502)** |
| Est. cost | $1.61 | $1.72 | $1.08 |
| Cost without the caching discount | $2.14 | $2.24 | $2.19 |
| Steps per episode | 4.18 | 3.78 | 3.62 |
| Input / output tokens | 5.57M / 387k | 6.26M / 302k | 6.54M / 192k |
| Parser retries | 13 | 9 | 3 |
| Infra errors | 0 | 0 | 0 |

Paired with each other run on the same task and seed (exact sign test):

| Compared with | Wins | Won only here / only there | p |
|---|---|---|---|
| Leaderboard replication | 439 → 529 | 103 / 13 | < 0.0001 |
| Positions alone | 504 → 529 | 41 / 16 | 0.001 |
| Positions alone, full credit only | 485 → 502 | 35 / 18 | 0.03 |
| Reasoning history alone | 449 → 529 | 95 / 15 | < 0.0001 |

## What it shows
- The best result of all the full runs. Positions does most of the work; page state and
  reasoning history add about 4 points on top of it.
- The largest gains over positions alone: `scroll-text-2` 0 → 5 (page state), `sign-agreement`
  +4, `bisect-angle` +4 (all partial credit), `resize-textarea` +3. The 16 losses are spread
  over 8 tasks, one or two each.
- Prompts are the longest of any run (about 2,900 input tokens per call), but episodes take the
  fewest steps and write the least output, so the cost without the caching discount is about the
  same as the replication's and the cost per win is the lowest.
- The DeepSeek balance fell $3.57 → $2.51 ($1.06), close to the $1.08 estimate.

## Caveats
- One run, on the same five development seeds that were used while building positions; no
  check on new seeds yet.
- The replication ran on a different Mac.
- Estimated costs depend on API caching (58% of input was cached here vs 32% for the
  replication); compare the costs without the discount.
