# Leaderboard + positions (shapes) + page state

Full run: 125 MiniWoB++ tasks x 5 seeds = 625 episodes, DeepSeek V4.1 Flash, thinking off, temperature 0.1.
Code: origin/page-positions at ed63167, flags `--variant leaderboard --positions shapes --page-state --full --seeds 5`.
Run id: 20261202T040500Z-f432256b. Ran at the same time as the reasoning history run (no slowdown measured).

| Metric | Value |
|---|---|
| Right | 508 / 625 (81.3%, 95% CI ±3.1) |
| Errored episodes | 0 |
| Total cost | $1.17 |
| Avg steps / episode | 3.84 |
| Wall time (sum of episodes) | 1.76 h |
| Wrong endings | 70 ran out of steps, 42 task ended wrong, 5 invalid URL |

Paired vs. baseline (leaderboard): +82 / -13, exact McNemar p < 0.0001.
Paired vs. positions alone: +22 / -18, p = 0.64.
