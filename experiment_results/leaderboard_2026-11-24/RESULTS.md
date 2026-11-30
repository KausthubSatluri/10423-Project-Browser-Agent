# Leaderboard replication (MiniWoB++, 2026-11-24)

Goal: replicate the BrowserGym leaderboard result for GenericAgent + gpt-oss-120b
(66.4 ± 1.9% on MiniWoB++) using DeepSeek flash with thinking off.

## Setup
- Variant: `leaderboard` (AgentLab FLAGS_GPT_4o preset, AXTree + pruned HTML, no screenshot)
- Action set: official `miniwob_all`; max 10 steps
- Model: deepseek-flash, thinking disabled, temperature 0.1 (AgentLab's gpt-oss-120b setting)
- 125 tasks x 5 seeds = 625 episodes

## Result
| | Success | SE |
|---|---|---|
| This run (DeepSeek flash) | **70.2%** (439/625) | 1.8% |
| Leaderboard (gpt-oss-120b) | 66.4% | 1.9% |

Within the planned replication window (62.6-70.2%); the gap is not statistically significant.

- Cost ~$1.61, wall time ~2.2 h, 0 infrastructure errors, 13 parser retries
- 76 tasks solved on every seed; 28 never solved (mostly drag/draw/visual tasks that need a screenshot)
- Failure endings: 113 out of steps, 68 task terminated (wrong answer), 5 invalid URL

## Files
`episodes.*` per-episode results, `steps.jsonl.gz` per-step prompts/actions, `run_config.json` full config.

Reproduce:
`python -m browser_agents.cli run --variant leaderboard --full --seeds 5 --execute`
