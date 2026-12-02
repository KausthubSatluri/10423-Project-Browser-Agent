# Harness change: positions (MiniWoB++, 2026-12-01)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
the prompt says where things are, in the units the existing `mouse_*` actions use
(`--positions shapes`). The model, the `miniwob_all` action list, temperature and step limit are
unchanged, and it is still text only.

- Every element gets its box (AgentLab's own `extract_coords="box"`).
- Shapes inside SVGs (circles, lines, polygons…), which have no bid, are listed with measured
  centers, boxes and points (up to 60; SVGs under 32×32 px are skipped as icons).
- A short guide: the visible area is 498×321 (the 332×214 window is zoomed 1.5×), mouse actions
  can't reach outside it, prefer bid actions when an element has a bid, and SVG numbers are not
  mouse positions.

Why: in the baseline, episodes that used mouse x, y won 1 of 120, and they made up 119 of the
186 failures. The page text never says where anything is.

Reproduce: `python -m browser_agents.cli run --variant leaderboard --positions shapes --full --seeds 5 --concurrency 1 --execute`

## Full run (625 episodes)
| | Leaderboard replication | + Positions |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **80.6% ± 1.6% (504)** |
| Success, full credit only (raw score 1) | 69.9% (437) | **77.6% (485)** |
| Est. cost | $1.61 | $1.72 |
| Cost without the caching discount | $2.14 | $2.24 |
| Total steps | 2,614 | 2,364 |
| Input / output tokens | 5.57M / 387k | 6.26M / 302k |
| Parser retries | 13 | 9 |
| Infra errors | 0 | 0 |

Paired by episode: 82 won only with positions, 17 only without (exact sign test p < 0.0001).
Full credit only: 65 / 17 (p < 0.0001). Without `terminal`: 502 vs 439 of 620. Without
`circle-center`: 499 vs 439 of 620. Counting each task once: 24 tasks up, 9 down (p ≈ 0.01);
full credit only 20 up, 9 down (p ≈ 0.06). More wins in every one of the five seed groups.

| Task group | Baseline | Positions | Gained / lost |
|---|---|---|---|
| 28 tasks where the baseline used mouse x, y (140) | 11 | **73** (55 full credit) | 67 / 5 |
| The other 97 tasks (485) | 428 | 431 | 15 / 12 (p ≈ 0.70) |

- From 0/5 to 5/5 with full credit: click-pie, click-pie-nodelay, click-shape, drag-circle,
  drag-single-shape, grid-coordinate. Also ascending-numbers 0 → 5, drag-box 0 → 4,
  drag-items 0 → 4, use-slider-2 +4, drag-items-grid and drag-shapes 0 → 3.
- Episodes using mouse x, y won 75 of 149 (56 with full credit), vs 1 of 120. All 67 gained
  wins on the 28 tasks used mouse x, y.
- Partial credit: 19 positions wins are partial vs 2 in the baseline. circle-center, draw-line
  and find-midpoint are 5/5 but all partial, right-angle 2/2 partial, ascending-numbers 1 of 5.
  circle-center accepts any click inside the circle, so it says little about accurate aim.
- Losses: use-colorwheel −3, form-sequence −3, scroll-text-2 −2, phone-book −2, and seven tasks
  with −1. In the use-colorwheel, form-sequence and use-slider replies we read, the model aimed
  with the mouse where the baseline typed or used the keyboard. phone-book looked unrelated.
- Prompt size: the median first prompt is 23% longer (about 310 tokens; 180 on the simplest
  pages, up to about 1,850 on busy ones). Total input is only 12% higher because there were
  10% fewer steps.

## Pilots (before the full run; rules in `PLAN.md`, written before any paid result)
Stage 1, first dev seed, fresh same-run baseline on this Mac, 28 mouse tasks + 8 at-risk controls:

| | Mouse tasks (28) | Gained / lost | Controls (8) | Est. cost (36 tasks) |
|---|---|---|---|---|
| Leaderboard replication | 2 | – | 8 | $0.130 |
| `--positions boxes` (boxes + guide only) | 11 | 11 / 2 (p ≈ 0.02) | 8 | $0.188 |
| `--positions shapes` | 16 | 16 / 2 (p ≈ 0.001) | 8 | $0.124 |

Stage 2 (second dev seed) compared shapes, shapes + `--pointer` (one line saying where the mouse
is and which button is held) and shapes + pointer + page state. It was stopped at 20 of 36 tasks
to start this full run (12, 12 and 13 wins on the same 20 mouse tasks), so the add-ons are
undecided and the full run uses shapes only.

## Limits
- One run on the five development seeds. The 28 tasks were chosen from baseline failures, and
  these seeds were studied while building the change, so the gain on them may be overstated.
  The planned check on new seeds (stage 3 in `PLAN.md`) has not been run.
- The baseline ran on a different Mac.
- Repeated seeds of one task are not independent; the task-level counts above are the more
  careful test.
- One DeepSeek call hung for about 11 minutes and failed with no response (circle-center, seed
  2655947709, before any action). That episode was rerun and won with partial credit.

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config,
`PLAN.md` the decision rules written before the pilots.
