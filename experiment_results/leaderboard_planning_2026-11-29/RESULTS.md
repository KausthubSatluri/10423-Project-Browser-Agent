# Ablation: planning (MiniWoB++, 2026-11-29)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
a planner call writes a plan at step 0, and the plan is shown in every action prompt
(`--variant planning`).

Reproduce (commit cc66cd0): `python -m browser_agents.cli run --variant planning --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | Planning |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **68.5% ± 1.9% (428)** |
| Est. cost | $1.61 | $1.88 |
| Cost without the caching discount | $2.14 | $2.40 |
| Total steps | 2,614 | 2,703 |
| Parser retries | 13 | 20 |
| Infra errors | 0 | 0 |

Paired by episode: 13 won only with planning, 24 only without (exact sign test p ≈ 0.10).
Without `terminal`: 426 vs 439 of 620 (11 gained, 24 lost, p ≈ 0.04).
13 of the 24 losses are in three tasks: use-colorwheel-2 (−5) and use-colorwheel (−4), where the
plan says to open the color picker first and the model did (the baseline typed the value
directly), and form-sequence-2 (−4), where the model used keyboard_type instead of fill.
The pattern is consistent; the cause is not proven.

Conclusion: no sign that planning helps; a small drop is possible but unconfirmed.

## Notes
- The plan is only logged at step 0 (`persistent_plan`), but it is in all 2,703 action prompts.
- 0 planner parse errors, so how to count them does not affect this run.
- The baseline ran on a different Mac. One run on the five development seeds.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
