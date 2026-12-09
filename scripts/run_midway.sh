#!/usr/bin/env bash
# Midway runs for the page-display and action experiments, in safe stages.
#
#   bash scripts/run_midway.sh smoke    # 1 paid episode per variant (cents)
#   bash scripts/run_midway.sh subset   # 5 tasks x 5 seeds per variant (cents)
#   bash scripts/run_midway.sh full     # 625 episodes per variant (a few dollars each)
#   bash scripts/run_midway.sh analyze  # tables + plots vs. the baseline
#
# Smoke and subset runs go to results_smoke/ and results_subset/ so they never
# mix into the full-run analysis in results/. Look at them between stages before moving on. Run from the repo root with
# the .venv active and DEEPSEEK_API_KEY in .env. All variants use the same
# canonical task/seed pairs as the baseline, so comparisons are paired.
set -euo pipefail

VARIANTS=(clean_page reduced_page coordinates)
CLI="python -m browser_agents.cli"

case "${1:-}" in
  check)
    python -m unittest discover
    for v in baseline "${VARIANTS[@]}"; do $CLI inspect --variant "$v" > /dev/null && echo "ok: $v"; done
    ;;
  smoke)
    for v in "${VARIANTS[@]}"; do
      $CLI run --variant "$v" --task miniwob.login-user --seed 0 --results-dir results_smoke --execute
    done
    echo "Now open results_smoke/<variant>/<run-id>/steps.jsonl and read one prompt per variant."
    ;;
  subset)
    $CLI run $(printf -- '--variant %s ' "${VARIANTS[@]}") --limit-tasks 5 --seeds 5 --results-dir results_subset --execute
    ;;
  full)
    # Sequential, one variant at a time; re-run the same command with
    # --run-id <id> --resume if it is interrupted.
    for v in "${VARIANTS[@]}"; do
      $CLI run --variant "$v" --full --seeds 5 --execute
    done
    ;;
  analyze)
    $CLI analyze --results-dir results/
    echo "See results/analysis/summary.md"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
