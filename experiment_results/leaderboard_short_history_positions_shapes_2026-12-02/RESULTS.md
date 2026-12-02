# Combination: positions + short history (MiniWoB++, 2026-12-02)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with two
options turned on together:

- `--positions shapes`: element boxes, measured SVG shapes and a short guide (see
  `experiment_results/leaderboard_positions_shapes_2026-12-01/RESULTS.md`).
- `short_history`: only the last 3 history steps are kept (`history_k: 3`).

The model, the `miniwob_all` action list, temperature and the 10-step limit are unchanged. Code
at `1a17f20` (no local changes). 125 tasks × 5 seeds = 625 episodes, concurrency 1, same five
development seeds as every other full run.

Reproduce: `python -m browser_agents.cli run --variant short_history --positions shapes --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | Positions alone | **Positions + short history** |
|---|---:|---:|---:|
| Success | 70.2% (439) | 80.6% (504) | **78.4% (490)** |
| Success, full credit only (raw score 1) | 69.9% (437) | 77.6% (485) | **75.7% (473)** |
| Est. cost | $1.61 | $1.72 | $0.86 |
| Cost without the caching discount | $2.14 | $2.24 | $2.29 |
| Steps per episode | 4.18 | 3.78 | 3.92 |
| Input / output tokens | 5.57M / 387k | 6.26M / 302k | 6.40M / 306k |
| Parser retries | 13 | 9 | 10 |
| Infra errors | 0 | 0 | 0 |

Paired with each other run on the same task and seed (exact sign test):

| Compared with | Wins | Won only here / only there | p |
|---|---|---|---|
| Leaderboard replication | 439 → 490 | 75 / 24 | < 0.0001 |
| Positions alone | 504 → 490 | 16 / 30 | 0.054 |
| Short history alone | 439 → 490 | 76 / 25 | < 0.0001 |

## What it shows
- Short history does not help positions and may hurt it (−14 wins, p ≈ 0.05).
- Most of the flips against positions alone first differed on identical prompts (steps 1–4),
  so they are chance. About 8 losses first differed at step 5, where the history starts being
  cut, and no gains did. Example: in `copy-paste` the cut history lost the earlier `Meta+a`, and
  the model restarted instead of submitting.
- The history only holds past actions, so cutting it saves almost no tokens: the cost without
  the caching discount is about the same as positions alone. The low estimated cost comes from
  caching (76% of input was cached here vs 28% for positions alone).
- One API connection error (drag-shapes-2, step 2) was retried and recovered. The Mac slept
  for about 6 minutes during the run; no episode was lost.

## Caveats
- One run, on the same five development seeds; the replication ran on a different Mac.
- Short history alone was run on a teammate's machine and account.
