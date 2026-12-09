# Reasoning history + page state (MiniWoB++, 2026-11-29)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with two changes
combined: the model's past reasoning is shown in the history (`--think-history`), and the selected
text and scroll positions are shown on the page (`--page-state`).

Reproduce: `python -m browser_agents.cli run --variant leaderboard --think-history --page-state --full --seeds 5 --execute`

## Full run (625 episodes)
| | Leaderboard replication | + Reasoning history | + Page state (change-note branch) | + Reasoning history + page state |
|---|---|---|---|---|
| Success | 70.2% ± 1.8% (439) | 71.8% ± 1.8% (449) | 72.5% (453) | **72.2% ± 1.8% (451)** |
| Cost | $1.61 | $1.18 | $1.42 | $1.27 |
| Total steps | 2,614 | 2,395 | – | 2,438 |
| Parser retries | 13 | 33 | – | 14 |
| Infra errors | 0 | 0 | 0 | 0 |

Paired by episode:
- vs. leaderboard replication: 18 won only with this setup, 6 only without (exact McNemar p ≈ 0.02).
  Largest gains: sign-agreement +3, scroll-text-2 +3, book-flight +2. No task dropped by more than 1.
- vs. reasoning history alone: 14 gained, 12 lost (p ≈ 0.85). Gains on scroll-text-2 (+4) and
  sign-agreement (+3); drag-items −2.

Combining the two does not beat either one alone: each gives about +2 points over the replication.
The page-state-only run was made on a different machine, so that comparison is looser.

## Pilot (25 random episodes, `--sample 25 --sample-seed 0`)
| Setup | Success | Cost |
|---|---|---|
| Leaderboard replication | 17/25 | $0.083 |
| + Reasoning history | 16/25 | $0.058 |
| + Reasoning history + page state | 17/25 | $0.056 |

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
