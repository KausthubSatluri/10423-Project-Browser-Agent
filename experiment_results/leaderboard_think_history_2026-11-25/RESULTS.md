# Harness improvement: reasoning history (MiniWoB++, 2026-11-25)

Same as the leaderboard replication (`experiment_results/leaderboard_2026-11-24`), with one change:
the model's past reasoning (`<think>`) is shown in the history (`--think-history`).

Reproduce: `python -m browser_agents.cli run --variant leaderboard --think-history --full --seeds 5 --execute`

## Full run (625 episodes)
| | Leaderboard replication | + Reasoning history |
|---|---|---|
| Success | 70.2% ± 1.8% (439) | **71.8% ± 1.8% (449)** |
| Cost | $1.61 | $1.18 |
| Wall time | 2.2 h | 2.1 h |
| Total steps | 2,614 | 2,395 |
| Parser retries | 13 | 33 |
| Infra errors | 0 | 0 |

Paired by episode: 20 won only with reasoning history, 10 only without (exact McNemar p ≈ 0.10).
Largest gains: book-flight 3→5, drag-items 0→3, drag-cube 0→2, stock-market 0→2. No task dropped by more than 1.

## Pilot: list/dropdown tasks (25 episodes)
use-autocomplete, use-autocomplete-nodelay, choose-list, choose-date, click-scroll-list × 5 seeds.

| Setup | Success | Cost |
|---|---|---|
| Text actions (leaderboard) | 21/25 | $0.10 |
| Text actions + reasoning history | 22/25 | $0.04 |
| Native tools, no action section | 16/25 | $0.09 |
| Native tools, action section restored | 19/25 | $0.06 |
| Native tools + reasoning history | 21/25 | $0.05 |

Without reasoning history the agent often re-typed an autocomplete prefix after choosing a suggestion,
erasing its answer. The native-tools prompt originally also dropped the Mac "use Meta instead of Control" note.
