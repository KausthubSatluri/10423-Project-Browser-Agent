from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
KNOWN_VARIANTS = {
    "baseline",
    "reduced_page",
    "clean_page",
    "coordinates",
    "planning",
    "self_check",
    "short_history",
    "native_tools",
    "leaderboard",
}


@dataclass
class ModelConfig:
    provider: str = "deepseek"
    model: str = "deepseek-flash"
    model_version: str | None = "DeepSeek-V4.1-Flash-1017"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.0
    thinking: str = "disabled"
    stream: bool = False
    timeout_seconds: float = 180.0
    max_retries: int = 4
    retry_initial_seconds: float = 2.0
    retry_max_seconds: float = 30.0
    max_total_tokens: int = 1_000_000
    max_input_tokens: int = 40_000
    max_output_tokens: int = 2_048
    # USD per one million tokens. Defaults are conservative 2026-11-15 peak
    # cache-miss prices and are persisted in run metadata.
    input_price_per_million: float = 0.30
    cached_input_price_per_million: float = 0.006
    output_price_per_million: float = 1.20

    def apply_environment(self) -> None:
        self.model = os.getenv("DEEPSEEK_MODEL", self.model)
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", self.base_url)
        self.model_version = os.getenv("DEEPSEEK_MODEL_VERSION", self.model_version)
        self.input_price_per_million = float(
            os.getenv("DEEPSEEK_INPUT_PRICE_PER_MILLION", self.input_price_per_million)
        )
        self.cached_input_price_per_million = float(
            os.getenv(
                "DEEPSEEK_CACHED_INPUT_PRICE_PER_MILLION",
                self.cached_input_price_per_million,
            )
        )
        self.output_price_per_million = float(
            os.getenv("DEEPSEEK_OUTPUT_PRICE_PER_MILLION", self.output_price_per_million)
        )

    def validate(self, require_key: bool = False, allow_nonzero_temperature: bool = False) -> None:
        if self.thinking not in ("disabled", "enabled"):
            raise ValueError("thinking must be 'disabled' or 'enabled'")
        if self.temperature != 0 and not allow_nonzero_temperature:
            raise ValueError("The reproducible baseline requires temperature=0.")
        if self.stream:
            raise ValueError("Streaming is intentionally disabled for the baseline.")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if require_key and not os.getenv(self.api_key_env):
            raise ValueError(f"Missing API key in environment variable {self.api_key_env}")


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    variants: list[str] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)
    prompt_token_budget: int = 40_000
    max_steps: int = 10
    history_k: int = 3
    use_ax_tree: bool = True
    use_html: bool = False
    use_screenshot: bool = False
    use_som: bool = False
    full_history: bool = True
    one_action_per_step: bool = True
    use_concrete_example: bool = True
    # Only consulted by the leaderboard preset (its default is False); the
    # other conditions already show past reasoning.
    use_think_history: bool = False
    # Tell the model when its actions leave the page text unchanged:
    # "off", "history" (a note under each such action in the history) or
    # "prominent" (a counted note under the goal, before the page).
    change_note: str = "off"
    # Show the selected text and scroll positions, which the HTML and AXTree omit.
    show_page_state: bool = False
    # --positions: "boxes" or "shapes" (see positions.py); the action list never changes.
    show_positions: str = "off"
    # --pointer: where the mouse is and whether a button is held (see pointer.py).
    show_pointer: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def has(self, variant: str) -> bool:
        return variant in self.variants

    def validate(self, require_key: bool = False) -> None:
        unknown = set(self.variants) - (KNOWN_VARIANTS - {"baseline"})
        if unknown:
            raise ValueError(f"Unknown variants: {sorted(unknown)}")
        if "native_tools" in self.variants and {"planning", "self_check"} & set(self.variants):
            raise ValueError(
                "native_tools cannot be combined with planning or self_check yet; "
                "those calls still read <action> text."
            )
        leaderboard = "leaderboard" in self.variants
        if not self.use_ax_tree:
            raise ValueError("All current conditions require the accessibility tree.")
        if self.use_html and not leaderboard:
            raise ValueError(
                "The named baseline is AXTree-only; HTML must remain disabled after set_benchmark()."
            )
        if self.use_screenshot or self.use_som:
            raise ValueError("The text-only experiments must not enable screenshots or SoM.")
        if self.show_positions not in ("off", "boxes", "shapes"):
            raise ValueError("show_positions must be 'off', 'boxes' or 'shapes'")
        if self.show_positions != "off" and (
            not self.has("leaderboard") or self.has("coordinates") or self.has("reduced_page")
        ):
            raise ValueError(
                "positions needs the leaderboard setup, without coordinates or reduced_page"
            )
        if self.change_note not in ("off", "history", "prominent"):
            raise ValueError("change_note must be 'off', 'history' or 'prominent'")
        if self.history_k < 1:
            raise ValueError("history_k must be at least 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        # The leaderboard replication matches AgentLab's gpt-oss-120b setting (0.1).
        self.model.validate(require_key=require_key, allow_nonzero_temperature=leaderboard)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return data


def load_experiment_config(
    variant: str = "baseline",
    *,
    combined: list[str] | None = None,
    config_dir: Path = CONFIG_DIR,
    env_file: Path | None = PROJECT_ROOT / ".env",
) -> ExperimentConfig:
    """Load baseline plus one or more controlled variant overlays."""
    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)

    requested = list(combined or ([] if variant == "baseline" else [variant]))
    unknown = set(requested) - (KNOWN_VARIANTS - {"baseline"})
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")

    merged = _read_yaml(config_dir / "baseline.yaml")
    for name in requested:
        merged = _deep_merge(merged, _read_yaml(config_dir / f"{name}.yaml"))

    model_data = merged.pop("model", {})
    model = ModelConfig(**model_data)
    model.apply_environment()
    name = variant if not combined else "+".join(requested)
    cfg = ExperimentConfig(name=name, variants=requested, model=model, **merged)
    if cfg.has("leaderboard"):
        # leaderboard.yaml describes the unmodified setup; keep the saved run
        # metadata true for the ablations that change the page or the actions.
        if cfg.has("reduced_page"):
            cfg.metadata["observation_claim"] = (
                "AXTree + pruned HTML, both reduced to visible interactive elements "
                "plus necessary context, no screenshot"
            )
        if cfg.has("coordinates"):
            cfg.metadata["action_claim"] = (
                "BrowserGym official miniwob_all action set without the bid actions (click, fill)"
            )
    cfg.validate(require_key=False)
    return cfg


def ensure_miniwob_url() -> str:
    """Use the vendored MiniWoB++ assets unless MINIWOB_URL is already set."""
    default = (PROJECT_ROOT / "miniwob" / "html" / "miniwob").resolve().as_uri() + "/"
    value = os.getenv("MINIWOB_URL", default)
    if not value.endswith("/"):
        value += "/"
    os.environ["MINIWOB_URL"] = value
    return value

