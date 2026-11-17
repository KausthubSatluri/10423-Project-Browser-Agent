#!/usr/bin/env python3
"""One-time setup: creates .venv, installs packages and the browser,
and makes `source .venv/bin/activate` also load your keys and the dataset path.

Run with any Python 3: `python3 setup_env.py`. The virtual environment itself
is built with Python 3.11 or 3.12, which is what AgentLab needs.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
MIN_VERSION = (3, 11)
MAX_VERSION = (3, 12)
HOOK_MARKER = "# project-env"


def find_python():
    """Return a Python 3.11 or 3.12 interpreter, or None if there isn't one."""
    if MIN_VERSION <= sys.version_info[:2] <= MAX_VERSION:
        return sys.executable
    check = "import sys; sys.exit(not ({}, {}) <= sys.version_info[:2] <= ({}, {}))".format(
        *MIN_VERSION, *MAX_VERSION
    )
    for name in ("python3.12", "python3.11", "python3", "python"):
        path = shutil.which(name)
        if path and subprocess.run([path, "-c", check]).returncode == 0:
            return path
    return None


def run(*cmd):
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def main():
    python = find_python()
    if python is None:
        sys.exit("Need Python 3.11 or 3.12 (e.g. 'brew install python@3.12').")

    run(python, "-m", "venv", VENV)
    bin_dir = VENV / ("Scripts" if sys.platform == "win32" else "bin")
    venv_python = bin_dir / ("python.exe" if sys.platform == "win32" else "python")

    run(venv_python, "-m", "pip", "install", "--upgrade", "pip")
    run(venv_python, "-m", "pip", "install", "-r", "requirements.txt")
    run(venv_python, "-m", "playwright", "install", "chromium")

    env_file = ROOT / ".env"
    if not env_file.exists():
        env_file.write_text(
            "# Fill in your own keys. Never commit .env.\n"
            "DEEPSEEK_API_KEY=\n"
            "DEEPSEEK_BASE_URL=https://api.deepseek.com\n"
            "DEEPSEEK_MODEL=deepseek-flash\n"
            "OPENROUTER_API_KEY=\n"
            "OPENAI_API_KEY=\n"
        )

    # Hook into the venv's activate script (only once).
    activate = bin_dir / "activate"
    if HOOK_MARKER not in activate.read_text():
        with activate.open("a") as f:
            f.write(
                "\n{marker}\n"
                'export MINIWOB_URL="file://{root}/miniwob/html/miniwob/"\n'
                'if [ -f "{root}/.env" ]; then set -a; . "{root}/.env"; set +a; fi\n'.format(
                    marker=HOOK_MARKER, root=ROOT.as_posix()
                )
            )

    print("Done. Add your keys to .env, then run: source {}/activate".format(bin_dir.relative_to(ROOT).as_posix()))


if __name__ == "__main__":
    main()
