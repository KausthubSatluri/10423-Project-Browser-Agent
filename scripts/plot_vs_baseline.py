"""Plot accuracy and cost of any runs against the baseline, in one or more sections.

Each run is paired with the baseline on the same task/seed episodes, so runs on a
subset of tasks are compared with the baseline on that same subset.

Usage (from the repo root):

    python scripts/plot_vs_baseline.py \
        --section "New changes" \
            experiment_results/leaderboard_positions_shapes_2026-12-01 \
            experiment_results/leaderboard_think_history_2026-11-25 \
        --section "Pairs · first 25 tasks" \
            results_pair_pilot/leaderboard+planning+short_history \
            results_pair_pilot/leaderboard+coordinates+self_check \
        --out results/charts/vs_baseline.png

A run is a folder that holds episodes.jsonl (or a folder with exactly one such
run folder inside it, like results_pair_pilot/<name>/), or the episodes.jsonl
file itself. To set its label, write "Label=path". Without a label, one is made
from the run's experiment name, e.g. leaderboard+planning+short_history ->
"+ Planning + Short history".

Errored episodes are left out, on both sides of each pair. Cost is each episode's
estimated_cost_usd, the same number the analyze command and RESULTS.md use; it
includes DeepSeek's caching discount, so it varies with how much was cached. Add
--no-cache-discount to price all input tokens at the full rate instead.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from math import comb
from pathlib import Path

DEFAULT_BASELINE = "experiment_results/leaderboard_2026-11-24"
NAMES = {
    "positions_shapes": "Positions",
    "positions_boxes": "Positions (boxes)",
    "think_history": "Reasoning history",
    "page_state": "Page state",
    "change_note_prominent": "Change note",
    "change_note": "Change note",
    "short_history": "Short history",
    "self_check": "Self-check",
    "reduced_page": "Reduced page",
    "clean_page": "Clean page",
}

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BETTER, WORSE, SAME = "#2a78d6", "#eb6834", "#a3a29c"


# ----------------------------- data -----------------------------

def find_episodes(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    if (p / "episodes.jsonl").is_file():
        return p / "episodes.jsonl"
    inner = sorted(p.glob("*/episodes.jsonl")) if p.is_dir() else []
    if len(inner) == 1:
        return inner[0]
    if len(inner) > 1:
        sys.exit(f"{path} holds {len(inner)} runs; point at one of them:\n  " + "\n  ".join(str(i.parent) for i in inner))
    sys.exit(f"No episodes.jsonl found for {path}")


def load(path: Path) -> dict:
    """Latest record per task::seed (a resumed run can repeat a key)."""
    rows = {}
    for line in path.open():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[row["episode_key"]] = row
    return rows


def default_label(rows: dict) -> str:
    experiment = next(iter(rows.values())).get("experiment", "run")
    parts = [p for p in experiment.split("+") if p != "leaderboard"]
    return "+ " + " + ".join(NAMES.get(p, p.replace("_", " ").capitalize()) for p in parts) if parts else experiment


def sign_test(gained: int, lost: int) -> float:
    m, k = gained + lost, min(gained, lost)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0


def episode_cost(row: dict, prices: tuple[float, float] | None) -> float:
    """Estimated cost with the caching discount, or tokens x full prices when prices are given."""
    if prices is None:
        return row.get("estimated_cost_usd") or 0.0
    return ((row.get("input_tokens") or 0) * prices[0] + (row.get("output_tokens") or 0) * prices[1]) / 1e6


def compare(label: str, run: dict, base: dict, prices: tuple[float, float] | None) -> dict:
    keys = [k for k in run if k in base and run[k]["status"] != "errored" and base[k]["status"] != "errored"]
    missing = [k for k in run if k not in base]
    if missing:
        print(f"warning: {label}: {len(missing)} episodes are not in the baseline and are left out", file=sys.stderr)
    if not keys:
        sys.exit(f"{label}: no episodes in common with the baseline")
    won = lambda r: r["status"] == "completed"
    diffs = [won(run[k]) - won(base[k]) for k in keys]
    n = len(keys)
    mean = sum(diffs) / n
    se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1) / n) if n > 1 else 0.0
    cost = lambda rows: sum(episode_cost(rows[k], prices) for k in keys)
    return {
        "label": label, "n": n, "keys": set(keys),
        "right": sum(won(run[k]) for k in keys), "base_right": sum(won(base[k]) for k in keys),
        "change": 100 * mean, "lo": 100 * (mean - 1.96 * se), "hi": 100 * (mean + 1.96 * se),
        "gained": diffs.count(1), "lost": diffs.count(-1), "p": sign_test(diffs.count(1), diffs.count(-1)),
        "cost": cost(run), "base_cost": cost(base),
        "errored": sum(r["status"] == "errored" for r in run.values()),
    }


# ----------------------------- chart -----------------------------

def nice_range(lo: float, hi: float, step: float) -> tuple[float, float]:
    return math.floor(lo / step) * step, math.ceil(hi / step) * step


def plot(sections: list[tuple[str, list[dict], dict]], title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 11})

    items, y = [], 0.0
    for name, rows, head in sections:
        items.append(("head", y, name, head)); y += 0.95
        for r in rows:
            items.append(("row", y, r["label"], r)); y += 0.85
        items.append(("line", y, None, None)); y += 0.55
    height = y - 0.55
    rows = [r for _, rs, _ in sections for r in rs]

    acc_lo, acc_hi = nice_range(min(0, *(r["lo"] for r in rows)) - 2, max(0, *(r["hi"] for r in rows)) + 2, 5)
    pcts = [100 * (r["cost"] / r["base_cost"] - 1) for r in rows]
    cost_lo, cost_hi = min(0, *pcts), max(0, *pcts)
    span = max(cost_hi - cost_lo, 20)
    cost_lo, cost_hi = cost_lo - (0.3 * span if cost_lo < 0 else 0.08 * span), cost_hi + 0.45 * span

    # Fixed margins in inches, so short and tall charts both lay out cleanly.
    fig_h = 0.5 * height + 2.1
    longest = max(len(r["label"]) for r in rows)
    left = min(0.4, max(0.2, 0.03 + 0.0072 * longest))
    fig = plt.figure(figsize=(14, fig_h), facecolor=SURF)
    gap = 3.0  # inches between the panels, for the text column
    unit = (14 * (0.95 - left) - gap) / 2.35
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=gap / (1.175 * unit), left=left, right=0.95,
                            top=1 - 1.05 / fig_h, bottom=0.85 / fig_h)
    acc, cst = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    for ax in (acc, cst):
        ax.set_facecolor(SURF)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=10)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(height + 0.2, -0.75)
        ax.axvline(0, color=INK2, lw=1.2, ls="--", zorder=1)
        ax.text(0, -0.72, "Baseline", ha="center", va="bottom", fontsize=10, color=INK2)

    ticks, labels = [], []
    for kind, yy, text, r in items:
        if kind == "head":
            acc.text(0.02, yy, f"{text}  ·  {r['n']} episodes  ·  baseline {r['acc']:.1f}%, ${r['cost']:.2f}",
                     transform=blended_transform_factory(fig.transFigure, acc.transData), fontsize=12, fontweight="bold", color=INK, va="center",
                     zorder=5, bbox=dict(boxstyle="square,pad=0.35", facecolor=SURF, edgecolor="none"))
            continue
        if kind == "line":
            if yy < height:
                yfig = fig.transFigure.inverted().transform(acc.transData.transform((0, yy)))[1]
                fig.add_artist(plt.Line2D([0.02, 0.98], [yfig, yfig], color=INK2, lw=1.2))
            continue
        ticks.append(yy); labels.append(text)
        color = BETTER if r["lo"] > 0 else WORSE if r["hi"] < 0 else SAME
        acc.plot([r["lo"], r["hi"]], [yy, yy], color=color, lw=2)
        for x in (r["lo"], r["hi"]):
            acc.plot([x, x], [yy - 0.15, yy + 0.15], color=color, lw=2)
        acc.plot(r["change"], yy, "o", ms=10, color=color, markeredgecolor=SURF, markeredgewidth=1.5, zorder=3)
        col = lambda inches: acc.get_yaxis_transform() + ScaledTranslation(inches, 0, fig.dpi_scale_trans)
        acc.text(1, yy, f"{r['change']:+.1f} pts", transform=col(0.15), va="center", fontsize=11, fontweight="bold", color=INK)
        acc.text(1, yy, f"{100 * r['right'] / r['n']:.1f}%", transform=col(1.15), va="center", fontsize=10.5, color=INK2)
        acc.text(1, yy, f"{r['right']}/{r['n']}", transform=col(1.85), va="center", fontsize=10, color=MUTED)
        pct = 100 * (r["cost"] / r["base_cost"] - 1)
        big = abs(pct) >= 10
        cst.barh(yy, pct, height=0.45, color=SAME, edgecolor="none", zorder=2)
        pad = 0.015 * (cost_hi - cost_lo)
        cst.text(pct + (pad if pct >= 0 else -pad), yy, f"{pct:+.0f}%   ${r['cost']:.2f}", va="center",
                 ha="left" if pct >= 0 else "right", fontsize=10,
                 fontweight="bold" if big else "normal", color=INK if big else INK2)

    acc.set_yticks(ticks)
    acc.set_yticklabels(labels, fontsize=11.5, color=INK)
    cst.set_yticks([])
    acc.set_xlim(acc_lo, acc_hi)
    xt = list(range(int(acc_lo), int(acc_hi) + 1, 5 if acc_hi - acc_lo <= 50 else 10))
    acc.set_xticks(xt)
    acc.set_xticklabels([f"{x:+d}" if x else "0" for x in xt])
    cst.set_xlim(cost_lo, cost_hi)
    cst.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    acc.set_xlabel("Accuracy change (points, 95% CI)", color=INK2, fontsize=10.5, labelpad=8)
    cst.set_xlabel("Cost change", color=INK2, fontsize=10.5, labelpad=8)

    fig.text(0.02, 1 - 0.3 / fig_h, title, fontsize=17, fontweight="bold", color=INK, va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURF)


# ----------------------------- main -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", nargs="+", action="append", required=True, metavar=("TITLE", "RUN"),
                    help='section title, then its runs ("path" or "Label=path"); repeat for more sections')
    ap.add_argument("--baseline", default=DEFAULT_BASELINE, help=f"baseline run (default: {DEFAULT_BASELINE})")
    ap.add_argument("--out", default="results/charts/vs_baseline.png", help="output PNG")
    ap.add_argument("--title", default="Accuracy and cost vs. baseline")
    ap.add_argument("--keep-order", action="store_true", help="keep the given order instead of sorting by accuracy change")
    ap.add_argument("--no-cache-discount", action="store_true",
                    help="price every input token at the full rate instead of using the estimated (cached) cost")
    ap.add_argument("--input-price", type=float, default=0.30,
                    help="USD per million input tokens, with --no-cache-discount (default 0.30)")
    ap.add_argument("--output-price", type=float, default=1.20,
                    help="USD per million output tokens, with --no-cache-discount (default 1.20)")
    args = ap.parse_args()

    base = load(find_episodes(args.baseline))
    prices = (args.input_price, args.output_price) if args.no_cache_discount else None
    sections = []
    for title, *specs in args.section:
        if not specs:
            sys.exit(f'Section "{title}" has no runs')
        rows = []
        for spec in specs:
            label, _, path = spec.rpartition("=") if "=" in spec and not Path(spec).exists() else ("", "", spec)
            run = load(find_episodes(path))
            rows.append(compare(label or default_label(run), run, base, prices))
        if not args.keep_order:
            rows.sort(key=lambda r: -r["change"])
        keys = set().union(*(r["keys"] for r in rows))
        if any(r["keys"] != rows[0]["keys"] for r in rows):
            print(f'warning: runs in "{title}" cover different episodes; each is still paired with the baseline '
                  "on its own episodes, and the header shows the baseline on all of them", file=sys.stderr)
        head = {"n": len(keys), "acc": 100 * sum(base[k]["status"] == "completed" for k in keys) / len(keys),
                "cost": sum(episode_cost(base[k], prices) for k in keys)}
        sections.append((title, rows, head))

    print(f"{'run':40s} {'n':>4s} {'acc':>6s} {'change':>8s} {'95% CI':>15s} {'+/-':>9s} {'p':>7s} {'cost':>7s} {'vs base':>8s}")
    for title, rows, head in sections:
        print(f"-- {title} (baseline {head['acc']:.1f}%, ${head['cost']:.2f}, {head['n']} episodes)")
        for r in rows:
            print(f"{r['label'][:40]:40s} {r['n']:4d} {100 * r['right'] / r['n']:5.1f}% {r['change']:+7.1f}  "
                  f"[{r['lo']:+5.1f}, {r['hi']:+5.1f}] {'+' + str(r['gained']) + '/-' + str(r['lost']):>9s} {r['p']:7.2g} "
                  f"${r['cost']:6.2f} {100 * (r['cost'] / r['base_cost'] - 1):+7.0f}%"
                  + (f"   ({r['errored']} errored left out)" if r["errored"] else ""))
    plot(sections, args.title, Path(args.out))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
