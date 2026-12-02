# Ablation: reduced page (MiniWoB++, 2026-11-29)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
the HTML and AXTree keep only interactive elements and their nearest label (`--variant reduced_page`).

Reproduce (commit cc66cd0): `python -m browser_agents.cli run --variant reduced_page --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | Reduced page |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **56.8% ± 2.0% (355)** |
| Est. cost | $1.61 | $1.60 |
| Cost without the caching discount | $2.14 | $1.98 |
| Total steps | 2,614 | 3,081 |
| Parser retries | 13 | 10 |
| Infra errors | 0 | 0 |

Paired by episode: 18 won only with reduced page, 102 only without (exact sign test p < 0.0001).
Without `terminal` (see the note below): 351 vs 439 of 620 (14 gained, 102 lost).
Twelve tasks went from 5/5 to 0/5, including find-word, form-sequence-3, guess-number,
identify-shape, multi-orderings and order-food.

Why: the reducer deletes text that the task needs, for example the equation in simple-algebra,
the table in read-table and the blocks in visual-addition. The median share of step-0 words
removed was 45% in the 102 lost episodes and 0% in the others. In two book-flight losses we
read, the model booked the only flight left on the page. So this tests "controls and nearby
labels only", not "less clutter". A gentler version that keeps all text is `clean_page`
(branch `reduced-page-keep-text`).

## Notes
- The baseline ran on a different Mac. `terminal` changed on all of our later runs on this Mac
  (its input was sometimes already focused at step 0), so we also report results without it.
- One run on the five development seeds.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
