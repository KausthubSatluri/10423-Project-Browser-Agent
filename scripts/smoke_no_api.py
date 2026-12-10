"""End-to-end smoke test of the real runner with a fake model (no API calls, no cost).

Runs a few real MiniWoB episodes through run_experiment for the given variants,
with the DeepSeek client replaced by a stub that always answers noop(), then runs
the analyzer. Checks that prompts build, logs are written and analysis works.

Usage: python smoke_no_api.py REPO_DIR OUT_DIR VARIANT [VARIANT ...]
"""
import os
import sys
from pathlib import Path

repo, out, *variants = sys.argv[1:]
sys.path.insert(0, repo)
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-fake-for-smoke-test")

from playwright.sync_api._generated import BrowserType  # noqa: E402

_orig = BrowserType.launch
BrowserType.launch = lambda self, *a, **kw: _orig(self, *a, **{"executable_path": "/usr/bin/google-chrome", **kw})

from agentlab.llm.llm_utils import AIMessage  # noqa: E402

from browser_agents import deepseek_backend  # noqa: E402
from browser_agents.analysis import analyze_results  # noqa: E402
from browser_agents.config import load_experiment_config  # noqa: E402
from browser_agents.runner import canonical_episode_specs, run_experiment  # noqa: E402

PROMPTS = []


class StubModel:
    def __call__(self, messages, **kwargs):
        PROMPTS.append(str(messages[-1]))
        return AIMessage("<think>stub</think>\n<action>\nnoop()\n</action>")

    def get_stats(self):
        return {}


deepseek_backend.DeepSeekModelArgs.make_model = lambda self: StubModel()

out = Path(out)
for variant in variants:
    cfg = load_experiment_config(variant, env_file=None)
    cfg.max_steps = 2
    specs, bench = canonical_episode_specs(seeds=1, limit_tasks=3)
    run_dir = run_experiment(cfg, specs, bench, results_root=out)
    print(variant, "->", run_dir)
print("prompts captured:", len(PROMPTS))
print("analysis ->", analyze_results(out))
