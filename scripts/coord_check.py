"""Free (no API) check that coordinate clicks land on their target on this machine.

Run from the repo root: python scripts/coord_check.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentlab.agents import dynamic_prompting as dp  # noqa: E402
from browsergym.experiments.loop import EnvArgs  # noqa: E402

from browser_agents.agent import make_prompt_flags  # noqa: E402
from browser_agents.config import ensure_miniwob_url, load_experiment_config  # noqa: E402
from browser_agents.runner import _device_pixel_ratio, normalize_bboxes  # noqa: E402

ensure_miniwob_url()
flags = make_prompt_flags(load_experiment_config("coordinates", env_file=None))
pre = dp.make_obs_preprocessor(flags.obs)
aset = flags.action.action_set.make_action_set()

for task, bid in (("miniwob.login-user", "16"), ("miniwob.login-user", "19")):
    env = EnvArgs(task_name=task, task_seed=1, max_steps=10, headless=True).make_env(
        action_mapping=aset.to_python_code, exp_dir=Path("/tmp/coord_check"))
    raw, _ = env.reset(seed=1)
    dpr = _device_pixel_ratio(env)
    ax = pre(normalize_bboxes(raw, dpr))["axtree_txt"]
    x, y = map(int, re.search(rf"\[{bid}\] textbox.*?center=\"\((\d+),(\d+)\)", ax).groups())
    obs, *_ = env.step(f"mouse_click({x}, {y})")
    print(f"{task} [{bid}]: dpr={dpr} center=({x},{y}) click_hits_target={obs.get('focused_element_bid') == bid}")
    env.close()
