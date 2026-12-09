# Experiment 1: Page display (proposal Table 1, row 1)

Run 2026-11-18 on DeepSeek-V4.1-Flash-1017, all 125 MiniWoB++ tasks × the 5 canonical
seeds (625 paired episodes per variant, same task/seed pairs as the baseline),
`max_steps=10`, code at commit `437a7ca` on branch `reduced-page-fixes`.
No infrastructure errors in either run. Total cost: $4.94.

## What each variant changes

| Variant | What the agent sees | Proposal mapping |
|---|---|---|
| Baseline | Full accessibility tree (AXTree), bids, no HTML | "Full page tree" |
| `reduced_page` | Only visible elements a user can click or type into, plus their ancestors and labels. Other page text (tables, paragraphs, names) is removed. | "Only clickable" |
| `clean_page` | The baseline AXTree minus redundant lines only (duplicate `InlineTextBox` text, empty text nodes, text repeating its parent's name). No information removed; ~36% fewer observation tokens. | Added: tests "long pages bury the important parts" without hiding content |

## Results

| Variant | Success | 95% CI | Single-step | Multi-step | Avg input tokens / episode | Avg steps | Cost | Cost / success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (earlier run) | ~50% | — | — | — | — | — | — | — |
| `clean_page` | **51.2%** | 47.3–55.1% | 53.3% | 50.6% | 11.8k | 5.4 | $2.36 | $0.0074 |
| `reduced_page` | **39.0%** | 35.3–42.9% | 44.4% | 37.6% | 13.6k | 6.2 | $2.58 | $0.0106 |

Paired on the same 625 task/seed pairs: `clean_page` succeeded where `reduced_page`
failed 85 times; the reverse happened 9 times (two-sided sign test p ≈ 1e-16).

Tasks where `reduced_page` lost most (clean → reduced, out of 5): `read-table` 5→0,
`read-table-2` 5→0, `find-word` 4→0, `social-media` 5→0, `simple-algebra` 5→0,
`guess-number` 5→0, `multi-orderings` 5→0, `form-sequence-3` 5→0, `text-transform` 4→0,
`drag-items` 4→0. Small gains: `click-scroll-list` 0→2, `drag-cube` 0→2, `click-menu` 0→1.

## Takeaways

1. **Hypothesis 1 is not supported on MiniWoB++.** Showing only clickable elements
   *lowers* success by 12 points. It fails tasks whose answer is in non-clickable
   text (tables, paragraphs, usernames, equations), which the variant hides.
2. **The smaller page does not save money.** The agent takes more steps when it is
   missing information, so `reduced_page` uses more input tokens per episode and
   costs 43% more per success.
3. **Removing clutter has no measurable effect** (51.2% vs. ~50%, inside the error
   bars, so "no effect" by the proposal's rule). MiniWoB pages are short (median
   ~130 observation tokens), so there is little to bury.

## Changes from the proposal and caveats

- `clean_page` was added; "only clickable" (`reduced_page`) keeps each control's
  labels, since without them textboxes are indistinguishable.
- The baseline is AXTree-only. About 16 tasks (~80 episodes) have click targets with
  no bid in the AXTree (e.g. `click-link`, `click-color`), which caps all variants.
- **Pending:** the paired comparison against the baseline run needs its
  `results/baseline/...` files; this folder only has the two variants. Copy the
  baseline run in and rerun:
  `python -m browser_agents.cli analyze --results-dir experiment_results/page_display_2026-11-18`.
- Failure labels (`failure_labels.csv`) are not filled in yet.

## Files

Per variant: `episodes.jsonl` / `episodes.csv` (one row per episode),
`run_config.json` (exact settings, seeds, code version), `steps.jsonl.gz` (every
prompt and action; `gunzip -k` to read), `failure_labels.csv` (template).
`analysis/` holds the analyzer output (`summary.md`, per-task and per-step-class
CSVs, charts).
