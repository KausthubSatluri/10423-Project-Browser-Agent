# 10423-Project-Browser-Agent
Our project for 10-423 (Generative AI) where we replicate, benchmark, and develop a new, lightweight browser use harness that (hopefully) matches existing published browser use capability.

## Setup
**Requires Python 3.11 or 3.12.** AgentLab does not support older or newer versions. Do this with `brew install python3.12`

1. Run `python3 setup_env.py` once. It finds a 3.11 or 3.12 install and uses that to build `.venv`.
2. Put your API keys in `.env`.
3. Run `source .venv/bin/activate` in each new terminal.

The MiniWoB++ tasks are already included in `miniwob/`, and they are the same version as in the papers.