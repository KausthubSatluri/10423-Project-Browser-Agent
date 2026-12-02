# Comparison with the leaderboard replication

Made with `python -m browser_agents.cli analyze --results-dir experiment_results/` on the three
full runs in this branch's `experiment_results/`. All are MiniWoB++, 125 tasks × 5 seeds = 625
episodes, DeepSeek flash with thinking off, the official `miniwob_all` actions and a 10-step
limit. Each run is paired with the replication on the same task and seed.

| | Leaderboard replication | + Reasoning history | + Positions |
|---|---:|---:|---:|
| Option | – | `--think-history` | `--positions shapes` |
| Wins | 439 | 449 | **504** |
| Success rate (95% CI) | 70.2% (66.5–73.7%) | 71.8% (68.2–75.2%) | **80.6% (77.4–83.5%)** |
| Change vs replication (95% CI) | – | +1.6 pts (−0.1 to +3.3) | **+10.4 pts (+7.4 to +13.4)** |
| Won only with the option / only without | – | 20 / 10 | 82 / 17 |
| Est. cost | $1.61 | $1.18 | $1.72 |
| Cost per win | $0.0037 | $0.0026 | $0.0034 |
| Mean steps per episode | 4.18 | 3.83 | 3.78 |
| Mean input tokens per episode | 8,913 | 10,113 | 10,022 |
| Mean output tokens per episode | 620 | 575 | 483 |
| Infrastructure errors | 0 | 0 | 0 |

## What it shows
- **Positions** raises the success rate by about 10 points. The gain is almost all on the 28
  tasks where the baseline used mouse x, y (11 → 73 wins); the other 97 tasks are about the same
  (428 → 431). Counting only full-credit wins (raw score 1), it is 437 → 485.
- **Reasoning history** is about +1.6 points, and its 95% interval includes zero.
- Both use more input tokens per episode but fewer steps. Positions costs about 7% more in
  total but less per win.

## Caveats
- The analyzer's intervals treat every episode as independent. The five seeds of one task are
  related, so the real uncertainty is larger.
- Estimated costs depend on API caching; see each run's `RESULTS.md` for the cost without it.
- One run each, on the same five development seeds that were used while building the options.
  The replication ran on a different Mac.

Each run's own details are in `experiment_results/<run>/RESULTS.md`. Other runs are on other
branches: the prominent note and page state on `change-note`; `reduced_page`, `planning` and
`coordinates` on `pranav_experiment1`; `self_check` and `short_history` on `pranav_experiment1`
in `results_leaderboard_ablations/`.
