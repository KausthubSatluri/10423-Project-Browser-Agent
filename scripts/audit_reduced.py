"""No-API audit of the reduced_page and clean_page observations on the canonical MiniWoB episodes.

For each task/seed it resets the real environment once (no model calls), builds the
baseline AXTree and the reduced_page AXTree with the repo's own flags and reducer,
and records how much was removed and whether anything the goal mentions was lost.

Usage: python audit_reduced.py REPO_DIR OUT_JSONL [--seeds N]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("out")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--chrome", default="/usr/bin/google-chrome")
args = ap.parse_args()
sys.path.insert(0, args.repo)

# Playwright's own Chromium can't be downloaded here; point it at system Chrome.
from playwright.sync_api._generated import BrowserType  # noqa: E402

_orig_launch = BrowserType.launch


def _launch(self, *a, **kw):
    kw.setdefault("executable_path", args.chrome)
    return _orig_launch(self, *a, **kw)


BrowserType.launch = _launch

import tiktoken  # noqa: E402
from agentlab.agents import dynamic_prompting as dp  # noqa: E402
from browsergym.experiments.loop import EnvArgs  # noqa: E402

from browser_agents.agent import make_prompt_flags  # noqa: E402
from browser_agents.config import ensure_miniwob_url, load_experiment_config  # noqa: E402
from browser_agents.observations import clean_axtree, filter_interactive_axtree  # noqa: E402
from browser_agents.runner import canonical_episode_specs  # noqa: E402

ensure_miniwob_url()
enc = tiktoken.get_encoding("cl100k_base")
base_cfg = load_experiment_config("baseline", env_file=None)
red_cfg = load_experiment_config("reduced_page", env_file=None)
base_pre = dp.make_obs_preprocessor(make_prompt_flags(base_cfg).obs)
red_pre = dp.make_obs_preprocessor(make_prompt_flags(red_cfg).obs)
action_set = make_prompt_flags(base_cfg).action.action_set.make_action_set()

ROLE_RE = re.compile(
    r"\[(\w+)\]\s+(button|checkbox|combobox|link|listbox|menuitem|option|radio|"
    r"searchbox|slider|spinbutton|switch|tab|textbox|treeitem)\b"
)
BID_RE = re.compile(r"\[(\w+)\]")


def goal_terms(goal: str) -> list[str]:
    """Strings the goal points at: quoted text and standalone numbers/words in quotes."""
    terms = re.findall(r'"([^"]+)"', goal) + re.findall(r"“([^”]+)”", goal)
    return [t.strip() for t in terms if t.strip()]


def goal_text(obs):
    g = obs.get("goal_object") or obs.get("goal")
    if isinstance(g, list):
        return "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in g)
    return str(g)


specs, _ = canonical_episode_specs(seeds=args.seeds, full=True)
done = set()
out = Path(args.out)
if out.exists():
    done = {json.loads(l)["key"] for l in out.read_text().splitlines() if l.strip()}

with out.open("a") as fh:
    for spec in specs:
        if spec.key in done:
            continue
        rec = {"key": spec.key, "task": spec.task, "seed": spec.seed}
        env = None
        try:
            env = EnvArgs(task_name=spec.task, task_seed=spec.seed, max_steps=10,
                          headless=True, record_video=False).make_env(
                action_mapping=action_set.to_python_code, exp_dir=Path("/tmp/audit_art"))
            raw, _ = env.reset(seed=spec.seed)
            full = base_pre(raw)["axtree_txt"]
            vis = red_pre(raw)["axtree_txt"]
            red = filter_interactive_axtree(vis)
            clean = clean_axtree(full)
            full_texts = {t for t in re.findall(r"StaticText '([^']+)'", full) if t.strip()}
            goal = goal_text(raw)
            full_l, red_l = full.lower(), red.lower()
            terms = goal_terms(goal)
            lost_terms = [t for t in terms if t.lower() in full_l and t.lower() not in red_l]
            full_ctrls = set(ROLE_RE.findall(full))
            red_bids = set(BID_RE.findall(red))
            lost_ctrls = sorted({f"{r}:{b}" for b, r in full_ctrls if b not in red_bids})
            rec.update(
                goal=goal,
                tok_full=len(enc.encode(full)),
                tok_reduced=len(enc.encode(red)),
                lines_full=len(full.splitlines()),
                lines_reduced=len(red.splitlines()),
                goal_terms=terms,
                lost_goal_terms=lost_terms,
                lost_controls=lost_ctrls,
                n_controls_full=len(full_ctrls),
                full_axtree=full if len(full) < 20000 else full[:20000],
                reduced_axtree=red,
                tok_clean=len(enc.encode(clean)),
                clean_missing_text=sorted(t for t in full_texts if t not in clean),
                clean_lost_goal_terms=[t for t in terms if t.lower() in full_l and t.lower() not in clean.lower()],
                clean_axtree=clean,
            )
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print(spec.key, rec.get("tok_full"), rec.get("tok_reduced"),
              len(rec.get("lost_goal_terms", [])), len(rec.get("lost_controls", [])),
              rec.get("error", ""), flush=True)
