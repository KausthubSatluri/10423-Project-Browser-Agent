# Leaderboard + positions (shapes) + reasoning history

Full run: 125 MiniWoB++ tasks x 5 seeds = 625 episodes, DeepSeek V4.1 Flash, thinking off, temperature 0.1.
Code: origin/page-positions at ed63167, flags `--variant leaderboard --positions shapes --think-history --full --seeds 5`.
Run id: 20261202T040500Z-a8271b19. Ran at the same time as the page state run (no slowdown measured).

| Metric | Value |
|---|---|
| Right | 524 / 625 (83.8%, 95% CI ±2.9) |
| Errored episodes | 0 |
| Total cost | $1.80 |
| Avg steps / episode | 3.64 |
| Wall time (sum of episodes) | 1.59 h |
| Wrong endings | 56 ran out of steps, 40 task ended wrong, 5 invalid URL |

Paired vs. baseline (leaderboard): +94 / -9, exact McNemar p < 0.0001.
Paired vs. positions alone: +34 / -14, p = 0.006.
