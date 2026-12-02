# Harness change: page state (MiniWoB++, 2026-11-28)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
the prompt shows the selected text and the scroll positions, which the HTML and AXTree leave
out (`--page-state`).

Reproduce: `python -m browser_agents.cli run --variant leaderboard --page-state --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | + Page state |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **72.5% ± 1.8% (453)** |
| Est. cost | $1.61 | $1.42 |
| Cost without the caching discount | $2.14 | $2.12 |
| Total steps | 2,614 | 2,525 |
| Parser retries | 13 | 22 |
| Infra errors | 0 | 0 |

Paired by episode: 19 won only with page state, 5 only without (exact sign test p ≈ 0.007).
Largest gains: terminal +4, scroll-text-2 +3, book-flight +2, sign-agreement +2.
Without `terminal`: 449 vs 439 of 620 (15 gained, 5 lost, p ≈ 0.04).

- `terminal` gains are not from page state: the prominent-note run (no page state, same Mac)
  won it 5/5, because the input was already focused at step 0.
- The clearest effect is scroll-text-2: 5/5 here and in the reasoning history + page state run
  (10/10), vs 6/20 in the four runs without page state (same five seeds each time). The model
  cites the scroll percentage in its reasoning.
- sign-agreement is not clear (6/10 with page state vs 7/20 without).
- Without `terminal`, 7 of the 15 gains and 4 of the 5 losses also happened in the note run, so
  part of the difference is run-to-run noise. The overall gain is unconfirmed.
- The lower estimated cost comes from caching; without the discount the cost is about the same.

## Pilot (45 episodes, same seeds)
Targets (daily-calendar, highlight-text, scroll-text-2, sign-agreement, text-editor): 4/25 → 9/25
(5 gained, 0 lost; p ≈ 0.06). Controls (copy-paste, scroll-text, social-media, use-autocomplete):
20/20 → 20/20. All gains were in scroll tasks (sign-agreement 1 → 3, scroll-text-2 2 → 5).

## Notes
- The baseline ran on a different Mac. One run on the five development seeds.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
