# Ablation: coordinates (MiniWoB++, 2026-11-29)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
the model acts by position instead of by element id. The action list is `miniwob_all` without
`click` and `fill`, and the page shows element centers (`--variant coordinates`).
This changes the action list, so the team still needs to confirm it is the comparison we want.

Reproduce (commit cc66cd0): `python -m browser_agents.cli run --variant coordinates --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | Coordinates |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **63.4% ± 1.9% (396)** |
| Est. cost | $1.61 | $2.03 |
| Cost without the caching discount | $2.14 | $2.88 |
| Total steps | 2,614 | 3,104 |
| Output tokens | 387k | 557k |
| Parser retries | 13 | 36 |
| Infra errors | 0 | 0 |

Paired by episode: 32 won only with coordinates, 75 only without (exact sign test p < 0.0001).
Without `terminal`: 392 vs 439 of 620 (28 gained, 75 lost).
Gains are mostly position tasks: circle-center, drag-items-grid and use-slider-2 (+4 each),
drag-items (+3). Losses include book-flight-nodelay, form-sequence-3, order-food,
social-media-some and use-colorwheel-2 (−5 each).

Why: the window is 332×214 CSS pixels, zoomed 1.5×, so mouse positions must be within
498×321. 33 of the 75 losses had a mouse action outside that area (0 of the 396 wins); the
page lists centers of off-screen elements and the model rarely scrolls. 36 of the other 42
losses used keyboard actions in place of fill (date and color inputs). Cause not proven.

## Notes
- devicePixelRatio was 2.0 in all 625 episodes; the Retina fix from `reduced-page-fixes` is included.
- The baseline ran on a different Mac. One run on the five development seeds.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.
