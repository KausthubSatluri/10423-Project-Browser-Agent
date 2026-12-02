# Harness change: prominent change note (MiniWoB++, 2026-11-28)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
when the model's actions leave the page text unchanged, a counted note under the goal says so
(`--change-note prominent`; scroll and keyboard_press are skipped, because they can work without
changing the text).

Reproduce: `python -m browser_agents.cli run --variant leaderboard --change-note prominent --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | + Prominent note |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **70.6% ± 1.8% (441)** |
| Est. cost | $1.61 | $1.78 |
| Cost without the caching discount | $2.14 | $2.31 |
| Total steps | 2,614 | 2,630 |
| Parser retries | 13 | 35 |
| Infra errors | 0 | 0 |

Paired by episode: 14 won only with the note, 12 only without (exact sign test p ≈ 0.85).
5 of the gains are `terminal` (0/5 → 5/5); on this Mac its input was already focused at step 0,
and the model typed into it directly, so the note did not cause them. Without `terminal`:
436 vs 439 of 620 (9 gained, 12 lost).

The note appeared in 132 episodes (7 → 6 wins there). In those episodes output tokens rose 48%
and parser failures went from 11 to 34. All 26 changed outcomes first diverged before any note
was shown. Conclusion: no sign that the note helps.

## Pilot (45 episodes, same seeds)
Targets: daily-calendar, highlight-text, scroll-text-2, sign-agreement, text-editor (25 episodes).
Controls: copy-paste, scroll-text, social-media, use-autocomplete (20 episodes).

| Setup | Targets | Controls |
|---|---|---|
| Leaderboard replication | 4/25 | 20/20 |
| + Note in the history (`--change-note history`) | 5/25 | 20/20 |
| + Prominent note | 3/25 | 20/20 |

## Notes
- The run stopped once when the DeepSeek balance ran out (402) and was resumed with `--resume`
  after a top-up; only the 484 unfinished episodes were rerun.
- The code was the `change-note` branch's options with page state not yet added (identical
  behaviour with page state off). The baseline ran on a different Mac.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
