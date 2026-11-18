from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any

from bgym import HighLevelActionSetArgs

from agentlab.agents import dynamic_prompting as dp
from agentlab.agents.generic_agent.generic_agent import GenericAgent
from agentlab.agents.generic_agent.generic_agent_prompt import GenericPromptFlags
from agentlab.llm import tracking
from agentlab.llm.llm_utils import (
    Discussion,
    HumanMessage,
    ParseError,
    SystemMessage,
    parse_html_tags_raise,
    retry,
)

from .actions import validate_action
from .config import ExperimentConfig
from .deepseek_backend import DeepSeekModelArgs
from .observations import clean_axtree, filter_interactive_axtree, prompt_reduction


# AgentLab otherwise asks Hugging Face for unknown model tokenizers. DeepSeek's
# server tokenizer is not packaged locally, so use tiktoken's local GPT-4
# encoding as a deterministic budgeting estimate while API usage remains the
# authoritative token count in results.
_agentlab_count_tokens = dp.count_tokens


def _offline_count_tokens(text, model="openai/gpt-4"):
    if "deepseek" in model.lower():
        model = "gpt-4"
    return _agentlab_count_tokens(text, model=model)


dp.count_tokens = _offline_count_tokens


_agentlab_action_prompt = dp.ActionPrompt


class _HarnessActionPrompt(_agentlab_action_prompt):
    """Correct AgentLab's hard-coded bid guidance for coord-only action sets."""

    def __init__(self, action_set, action_flags):
        super().__init__(action_set, action_flags)
        action_names = set(getattr(action_set, "action_set", {}))
        if "mouse_click" in action_names and "click" not in action_names:
            self._prompt = self._prompt.replace(
                "The primary way of referring to\nelements in the page is through bid which are specified in your observations.",
                "This condition uses viewport coordinates from the AXTree. Refer to targets with the provided real (x, y) center coordinates; bids are context labels only and are not valid coordinate action arguments.",
            )


dp.ActionPrompt = _HarnessActionPrompt


def _goal_text(goal_object: Any) -> str:
    if isinstance(goal_object, str):
        return goal_object
    if isinstance(goal_object, list):
        pieces = []
        for item in goal_object:
            if isinstance(item, dict):
                pieces.append(str(item.get("text", item.get("content", ""))))
            else:
                pieces.append(str(item))
        return "\n".join(pieces)
    return str(goal_object)


def make_prompt_flags(config: ExperimentConfig) -> GenericPromptFlags:
    coordinate_mode = config.has("coordinates")
    reduced = config.has("reduced_page")
    action_args = HighLevelActionSetArgs(
        subsets=("coord",) if coordinate_mode else ("bid",),
        multiaction=False,
        strict=False,
        retry_with_force=True,
        demo_mode="off",
    )
    obs = dp.ObsFlags(
        use_html=False,
        use_ax_tree=True,
        use_tabs=False,
        use_focused_element=True,
        use_error_logs=True,
        use_history=True,
        use_past_error_logs=True,
        use_action_history=True,
        use_think_history=True,
        use_diff=False,
        use_screenshot=False,
        use_som=False,
        extract_visible_tag=coordinate_mode or reduced,
        extract_clickable_tag=coordinate_mode or reduced,
        extract_coords="center" if coordinate_mode else "False",
        filter_visible_elements_only=reduced,
        # Keep visible label/static-text nodes until our deterministic reducer
        # has attached relevant context to controls.
        filter_with_bid_only=False,
    )
    return GenericPromptFlags(
        obs=obs,
        action=dp.ActionFlags(
            action_set=action_args,
            long_description=True,
            individual_examples=True,
            multi_actions=False,
            is_strict=False,
        ),
        use_plan=False,
        use_criticise=False,
        use_thinking=True,
        use_memory=False,
        use_concrete_example=True,
        use_abstract_example=False,
        use_hints=True,
        max_prompt_tokens=config.prompt_token_budget,
    )


def apply_benchmark_without_html(flags: GenericPromptFlags, benchmark) -> None:
    """Apply benchmark settings, then undo AgentLab's MiniWoB HTML override."""
    flags.obs.use_tabs = benchmark.is_multi_tab
    # Do not copy benchmark.high_level_action_set_args: the baseline deliberately
    # uses bid-only actions and the coordinate condition uses coord-only actions.
    flags.obs.use_html = False
    flags.obs.use_ax_tree = True
    flags.obs.use_screenshot = False
    flags.obs.use_som = False


class DeepSeekGenericAgent(GenericAgent):
    """GenericAgent with controlled, composable harness variations."""

    def __init__(self, config: ExperimentConfig, flags: GenericPromptFlags | None = None):
        self.harness_config = config
        model_args = DeepSeekModelArgs.from_config(config.model)
        super().__init__(
            chat_model_args=model_args,
            flags=flags or make_prompt_flags(config),
            max_retry=config.model.max_retries,
        )
        self._base_extra_instructions = self.flags.extra_instructions
        self.last_observation_stats: dict[str, Any] = {}

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        self.last_observation_stats = {}
        if self.harness_config.has("reduced_page") or self.harness_config.has("clean_page"):
            original = processed["axtree_txt"]
            reduced = original
            if self.harness_config.has("reduced_page"):
                reduced = filter_interactive_axtree(reduced)
            if self.harness_config.has("clean_page"):
                reduced = clean_axtree(reduced)
            processed["axtree_txt"] = reduced
            self.last_observation_stats = prompt_reduction(original, reduced)
        return processed

    def _truncate_history(self) -> None:
        if not self.harness_config.has("short_history"):
            return
        k = self.harness_config.history_k
        self.obs_history = self.obs_history[-k:]
        self.actions = self.actions[-k:]
        self.memories = self.memories[-k:]
        self.thoughts = self.thoughts[-k:]

    def _make_initial_plan(self, obs: dict) -> tuple[str, Discussion, dict[str, Any]]:
        system = SystemMessage(
            "You make concise browser-task plans. Do not solve the task using hidden answers."
        )
        human = HumanMessage(
            f"""Create a short persistent plan for this browser task. Use only the goal and current accessibility tree. Return exactly one <plan>...</plan> block.\n\nGoal:\n{_goal_text(obs['goal_object'])}\n\nAXTree:\n{obs['axtree_txt']}"""
        )
        messages = Discussion([system, human])

        def parser(text: str) -> dict[str, str]:
            return parse_html_tags_raise(text, keys=["plan"], merge_multiple=True)

        with tracking.set_tracker("planning") as tracker:
            answer = retry(
                self.chat_llm,
                messages,
                n_retry=self.max_retry,
                parser=parser,
            )
        stats = tracker.stats | {
            "planning_api_calls": (len(messages) - 2) // 2 + 1,
            "planning_plan": answer["plan"],
        }
        stats["planning_parser_failures"] = max(0, stats["planning_api_calls"] - 1)
        return answer["plan"], messages, stats

    def _review_action(
        self, obs: dict, proposed: str
    ) -> tuple[str, bool, Discussion, dict[str, Any]]:
        system = SystemMessage(
            "Review one proposed browser action. You have no ground-truth answer or success checker."
        )
        human = HumanMessage(
            f"""Review the proposed action against the goal and current observation. Return <decision>accept</decision> or <decision>revise</decision>, followed by exactly one valid <action>...</action>. Even when accepting, repeat the proposed action in the action block.\n\nGoal:\n{_goal_text(obs['goal_object'])}\n\nAXTree:\n{obs['axtree_txt']}\n\nProposed action:\n{proposed}\n\nAllowed actions:\n{self.action_set.describe(with_long_description=False, with_examples=True)}"""
        )
        messages = Discussion([system, human])

        def parser(text: str) -> dict[str, str]:
            try:
                parsed = parse_html_tags_raise(
                    text, keys=["decision", "action"], merge_multiple=True
                )
                decision = parsed["decision"].strip().lower()
                if decision not in {"accept", "revise"}:
                    raise ValueError("decision must be accept or revise")
                validate_action(
                    parsed["action"],
                    self.action_set,
                    coordinate_mode=self.harness_config.has("coordinates"),
                )
                return parsed
            except (ValueError, TypeError) as exc:
                raise ParseError(str(exc)) from exc

        with tracking.set_tracker("review") as tracker:
            parsed = retry(
                self.chat_llm,
                messages,
                n_retry=self.max_retry,
                parser=parser,
            )
        final = parsed["action"]
        accepted = parsed["decision"].strip().lower() == "accept" and final.strip() == proposed.strip()
        stats = tracker.stats | {
            "review_api_calls": (len(messages) - 2) // 2 + 1,
            "review_accepted": int(accepted),
            "review_revised": int(not accepted),
        }
        stats["review_parser_failures"] = max(0, stats["review_api_calls"] - 1)
        return final, accepted, messages, stats

    def get_action(self, obs):
        self._truncate_history()
        planning_messages = None
        planning_stats: dict[str, Any] = {}
        if self.harness_config.has("planning") and self.plan == "No plan yet":
            self.plan, planning_messages, planning_stats = self._make_initial_plan(obs)

        if self.harness_config.has("planning"):
            plan_instruction = (
                "Follow this persistent episode plan while choosing only the next action. "
                f"Do not rewrite the plan in your response.\n{self.plan}"
            )
            self.flags.extra_instructions = "\n".join(
                x for x in [self._base_extra_instructions, plan_instruction] if x
            )

        proposed, info = super().get_action(obs)
        info["stats"].update(planning_stats)
        info["stats"].update(self.last_observation_stats)
        if info.extra_info is None:
            info.extra_info = {}
        extra = info.extra_info
        extra["harness_config"] = self.harness_config.to_dict()
        extra["proposed_action"] = proposed
        if planning_messages is not None:
            extra["planning_messages"] = planning_messages
            extra["persistent_plan"] = self.plan

        final = proposed
        if self.harness_config.has("self_check") and proposed is not None:
            final, accepted, review_messages, review_stats = self._review_action(obs, proposed)
            info["stats"].update(review_stats)
            extra["review_messages"] = review_messages
            extra["review_accepted"] = accepted
            extra["final_action"] = final
            self.actions[-1] = final
        else:
            extra["final_action"] = final
        return final, info

    def reset(self, seed=None):
        super().reset(seed=seed)
        if hasattr(self, "flags"):
            self.flags.extra_instructions = getattr(self, "_base_extra_instructions", None)
        self.last_observation_stats = {}


def make_agent(config: ExperimentConfig, benchmark=None) -> DeepSeekGenericAgent:
    flags = make_prompt_flags(config)
    if benchmark is not None:
        apply_benchmark_without_html(flags, benchmark)
    return DeepSeekGenericAgent(config=config, flags=copy.deepcopy(flags))

