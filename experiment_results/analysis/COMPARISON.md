# Comparison with the leaderboard replication

Made with `python -m browser_agents.cli analyze --results-dir experiment_results/` on the ten
full runs in this branch's `experiment_results/`. All are MiniWoB++, 125 tasks × 5 seeds = 625
episodes, DeepSeek flash with thinking off, the official `miniwob_all` actions (except
`coordinates`, which removes click and fill) and a 10-step limit. Each run is paired with the
replication on the same task and seed.

## Success
| Run | Option(s) | Wins | Success rate (95% CI) | Change vs replication (95% CI) | Won only with / only without |
|---|---|---:|---:|---:|---:|
| Leaderboard replication | – | 439 | 70.2% (66.5–73.7%) | – | – |
| **Positions + page state + reasoning history** | `--positions shapes --page-state --think-history` | **529** | **84.6% (81.6–87.3%)** | **+14.4 pts (+11.2 to +17.6)** | 103 / 13 |
| Positions | `--positions shapes` | 504 | 80.6% (77.4–83.5%) | +10.4 pts (+7.4 to +13.4) | 82 / 17 |
| Positions + short history | `--variant short_history --positions shapes` | 490 | 78.4% (75.0–81.4%) | +8.2 pts (+5.1 to +11.2) | 75 / 24 |
| Page state | `--page-state` | 453 | 72.5% (68.8–75.8%) | +2.2 pts (+0.7 to +3.8) | 19 / 5 |
| Reasoning history | `--think-history` | 449 | 71.8% (68.2–75.2%) | +1.6 pts (−0.1 to +3.3) | 20 / 10 |
| Change note | `--change-note prominent` | 441 | 70.6% (66.9–74.0%) | +0.3 pts (−1.3 to +1.9) | 14 / 12 |
| Planning | `--variant planning` | 428 | 68.5% (64.7–72.0%) | −1.8 pts (−3.7 to +0.1) | 13 / 24 |
| Coordinates | `--variant coordinates` | 396 | 63.4% (59.5–67.0%) | −6.9 pts (−10.1 to −3.7) | 32 / 75 |
| Reduced page | `--variant reduced_page` | 355 | 56.8% (52.9–60.6%) | −13.4 pts (−16.7 to −10.2) | 18 / 102 |

Counting only full-credit wins (raw score 1): replication 437, positions 485, positions + short
history 473, positions + page state + reasoning history 502.

## Cost
| Run | Est. cost | Cost without the caching discount | Cost per win (est.) | Steps per episode | Input / output tokens per episode |
|---|---:|---:|---:|---:|---:|
| Leaderboard replication | $1.61 | $2.14 | $0.0037 | 4.18 | 8,913 / 620 |
| Positions + page state + reasoning history | $1.08 | $2.19 | $0.0020 | 3.62 | 10,468 / 307 |
| Positions | $1.72 | $2.24 | $0.0034 | 3.78 | 10,022 / 483 |
| Positions + short history | $0.86 | $2.29 | $0.0017 | 3.92 | 10,234 / 489 |
| Page state | $1.42 | $2.12 | $0.0031 | 4.04 | 8,709 / 645 |
| Reasoning history | $1.18 | $2.33 | $0.0026 | 3.83 | 10,113 / 575 |
| Change note | $1.77 | $2.31 | $0.0040 | 4.21 | 9,156 / 797 |
| Planning | $1.88 | $2.40 | $0.0044 | 4.32 | 10,549 / 561 |
| Coordinates | $2.03 | $2.88 | $0.0051 | 4.97 | 11,808 / 891 |
| Reduced page | $1.60 | $1.98 | $0.0045 | 4.93 | 7,991 / 637 |

No run had infrastructure errors.

## What it shows
- **Positions** is the largest single gain (about +10 points). It is almost all on the 28 tasks
  where the replication used mouse x, y (11 → 73 wins); the other 97 tasks are about the same.
- **Positions + page state + reasoning history** is the best run (+14.4 points). Against
  positions alone it is 529 vs 504 (41 won only here, 16 only there, p ≈ 0.001; full credit
  502 vs 485, p ≈ 0.03). Page state fixes `scroll-text-2` (0 → 5 of 5 over positions alone).
- **Short history** doesn't help positions: 490 vs 504 (16 / 30, p ≈ 0.05). About 8 of the
  losses first differed at step 5, where the history starts being cut.
- **Page state** alone is +2.2 points (19 / 5), almost all on scrolling tasks (`scroll-text-2`
  2 → 5 of 5). Four of its gains are `terminal`, which also improved without page state on this
  Mac, so don't credit those to it (see its `RESULTS.md`).
- **Reasoning history** alone is about +1.6 points, and its 95% interval includes zero.
- **The change note** shows no gain (+0.3 points, 14 / 12) and costs about 8% more.
- **Planning**, **coordinates** and **reduced page** lower the success rate. Reduced page deletes
  text the tasks need; coordinates removes click and fill, so the model has to aim the mouse for
  everything.
- Costs: the estimated costs mostly reflect API caching (28–76% of input was cached), so compare
  the costs without the discount. On that measure most runs are within about 12% of the
  replication (planning is +12%); coordinates is about +35%. Options that add prompt text (positions, page state,
  reasoning history) are offset by fewer steps and less output.

## Caveats
- The analyzer's intervals treat every episode as independent. The five seeds of one task are
  related, so the real uncertainty is larger.
- One run each, on the same five development seeds that were used while building the options.
  The replication ran on a different Mac.

Each run's own details are in `experiment_results/<run>/RESULTS.md`. Other runs are elsewhere:
`self_check` and `short_history` alone in `results_leaderboard_ablations/`; the pairwise pilot
(first 25 tasks) in `results_pair_pilot/`; positions + planning + short history in
`results_positions_combinations/`; positions + reasoning history, positions + page state and
reasoning history + page state on `page-state-think-history`. The page state and change note runs
were copied here from the `change-note` branch.

To chart any runs against the replication, use `scripts/plot_vs_baseline.py` (run it with `-h`).
