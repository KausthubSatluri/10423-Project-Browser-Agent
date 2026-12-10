from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any

from bgym import HighLevelActionSetArgs
from browsergym.experiments.agent import AgentInfo

from agentlab.agents import dynamic_prompting as dp
from agentlab.agents.generic_agent import generic_agent
from agentlab.agents.generic_agent.generic_agent import GenericAgent
from agentlab.agents.generic_agent.generic_agent_prompt import GenericPromptFlags, MainPrompt
from agentlab.llm import tracking
from agentlab.llm.llm_utils import (
    AIMessage,
    Discussion,
    HumanMessage,
    ParseError,
    SystemMessage,
    parse_html_tags_raise,
    retry,
)

from .actions import CoordinateMiniwobActionSetArgs, validate_action
from .config import ExperimentConfig
from .deepseek_backend import DeepSeekModelArgs
from .observations import (
    clean_axtree,
    filter_interactive_axtree,
    filter_interactive_html,
    prompt_reduction,
)
from .tools import (
    NATIVE_TOOLS_ACTION_NOTE,
    NATIVE_TOOLS_SYSTEM_SUFFIX,
    build_tools,
    describe_tool_calls,
    tool_call_to_action,
)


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


def _coordinate_only(action_set) -> bool:
    names = set(getattr(action_set, "action_set", {}))
    return "mouse_click" in names and "click" not in names


_agentlab_action_prompt = dp.ActionPrompt


class _HarnessActionPrompt(_agentlab_action_prompt):
    """Correct AgentLab's hard-coded bid guidance for coord-only action sets."""

    def __init__(self, action_set, action_flags):
        super().__init__(action_set, action_flags)
        if _coordinate_only(action_set):
            self._prompt = self._prompt.replace(
                "The primary way of referring to\nelements in the page is through bid which are specified in your observations.",
                "This condition uses viewport coordinates from the AXTree. Refer to targets with the provided real (x, y) center coordinates; bids are context labels only and are not valid coordinate action arguments.",
            )


dp.ActionPrompt = _HarnessActionPrompt


def _swap(text: str, old: str, new: str) -> str:
    if old not in text:
        raise ValueError(f"AgentLab prompt text not found: {old!r}")
    return text.replace(old, new)


class _HarnessMainPrompt(MainPrompt):
    """Replace AgentLab's other bid instructions for coord-only action sets.

    AgentLab also tells the model to use bids in the AXTree note, the hints and
    both parts of the concrete example, whose click('a324') is not an allowed
    action here. Prompts for every other action set are unchanged.
    """

    def __init__(self, action_set, **kwargs):
        super().__init__(action_set=action_set, **kwargs)
        if not _coordinate_only(action_set):
            return
        self.obs.ax_tree._prompt = _swap(
            self.obs.ax_tree._prompt,
            "Always use bid to refer to elements in your actions.",
            "Use coordinates, not bids, to refer to elements in your actions.",
        )
        self.hints._prompt = _swap(
            self.hints._prompt,
            "Make sure to use bid to identify elements when using commands.",
            "Make sure to use coordinates to identify elements when using commands.",
        )
        self.think._concrete_ex = _swap(
            self.think._concrete_ex,
            'click with the bid "a324"',
            "mouse_click at its center (125, 210)",
        )
        self.action_prompt._concrete_ex = _swap(
            self.action_prompt._concrete_ex, "click('a324')", "mouse_click(125, 210)"
        )


generic_agent.MainPrompt = _HarnessMainPrompt


# --change-note: shown in the history under an action that left the page text
# identical and raised no error. Scroll position and text selection are not in
# the HTML or AXTree, so an action that changed only those also looks unchanged.
CHANGE_NOTE = (
    "Note: the page text did not change after this action. Some effects, like "
    "scrolling inside a box or selecting text, are not shown here."
)

_agentlab_history_step = dp.HistoryStep


class _HarnessHistoryStep(_agentlab_history_step):
    """Add the change note to a history step when its observation carries one.

    Only --change-note runs put a note on observations, so every other
    condition renders exactly as AgentLab's own HistoryStep.
    """

    def __init__(self, previous_obs, current_obs, *args, **kwargs):
        super().__init__(previous_obs, current_obs, *args, **kwargs)
        self.change_note = current_obs.get("change_note", "")

    @property
    def _prompt(self) -> str:
        prompt = super()._prompt
        if self.change_note:
            prompt += f"\n{self.change_note}\n"
        return prompt


dp.HistoryStep = _HarnessHistoryStep


_agentlab_observation = dp.Observation


class _HarnessObservation(_agentlab_observation):
    """Add a "Page state" section after the focused element (--page-state only)."""

    def __init__(self, obs, flags) -> None:
        super().__init__(obs, flags)
        positions = obs.get("positions")
        if positions:
            # Boxes are measured from the visible area, so they change on scroll.
            self.ax_tree._prompt = _swap(
                self.ax_tree._prompt,
                "are relative to the top left corner of the page.",
                "are relative to the top left corner of the visible area.",
            )
            self.focused_element._prompt += f"\n## Mouse positions:\n{positions}\n"
        pointer = obs.get("pointer")
        if pointer:
            self.focused_element._prompt += f"\n## Mouse pointer:\n{pointer}\n"
        page_state = obs.get("page_state")
        if page_state:
            self.focused_element._prompt += f"\n## Page state:\n{page_state}\n"


dp.Observation = _HarnessObservation


# --change-note prominent: actions that can work without changing the page text.
BLIND_SPOT_ACTIONS = ("scroll", "keyboard_press")


def prominent_change_note(unchanged_run: list[str]) -> str:
    """Note shown under the goal, before the page, while actions keep doing nothing."""
    if not unchanged_run:
        return ""
    if len(unchanged_run) == 1:
        return (
            f"Note: your recent action {unchanged_run[-1]} did not change the page text. "
            "If it was meant to change something, do not repeat it: try a different "
            "element or a different kind of action."
        )
    shown = ", ".join(unchanged_run[-3:])
    more = ", ..." if len(unchanged_run) > 3 else ""
    return (
        f"Note: your {len(unchanged_run)} recent actions ({shown}{more}) did not change the "
        "page text. Repeating them will not help: try a different element or a "
        "different kind of action."
    )


def page_signature(obs: dict, obs_flags) -> tuple:
    """The page parts the prompt shows: HTML (when on), AXTree, focused element
    and, with --page-state, the page state."""
    html = obs.get(obs_flags.html_type) if obs_flags.use_html else None
    return (
        html,
        obs.get("axtree_txt"),
        obs.get("focused_element_bid"),
        obs.get("page_state"),
        obs.get("positions"),
    )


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
    if config.has("leaderboard"):
        # AgentLab's standard text-model preset, unmodified unless an ablation
        # below changes it.
        from agentlab.agents.generic_agent.agent_configs import FLAGS_GPT_4o

        flags = copy.deepcopy(FLAGS_GPT_4o)
        flags.max_prompt_tokens = config.prompt_token_budget
        if config.use_think_history:
            flags.obs.use_think_history = True
        # The preset already shows the visible and clickable tags. These two
        # flags apply to both the HTML and the AXTree.
        if config.has("coordinates"):
            flags.obs.extract_coords = "center"
        elif config.show_positions != "off":
            flags.obs.extract_coords = "box"
        if config.has("reduced_page"):
            flags.obs.filter_visible_elements_only = True
        if config.has("native_tools"):
            # Both examples show the <action> text format, which tools replace.
            flags.use_concrete_example = False
            flags.use_abstract_example = False
        return flags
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
        # native_tools replaces the text answer format, so its example goes too.
        use_concrete_example=config.use_concrete_example and not config.has("native_tools"),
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


def apply_benchmark_as_agentlab(flags: GenericPromptFlags, benchmark) -> None:
    """Exactly what AgentLab's GenericAgentArgs.set_benchmark() does (demo mode off)."""
    if benchmark.name.startswith("miniwob"):
        flags.obs.use_html = True
    flags.obs.use_tabs = benchmark.is_multi_tab
    flags.action.action_set = copy.deepcopy(benchmark.high_level_action_set_args)
    if flags.action.multi_actions is not None:
        flags.action.action_set.multiaction = flags.action.multi_actions
    if flags.action.is_strict is not None:
        flags.action.action_set.strict = flags.action.is_strict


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
        self._last_page_signature: tuple | None = None
        self._unchanged_run: list[str] = []
        self.tools = build_tools(self.action_set) if config.has("native_tools") else None

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        self.last_observation_stats = {}
        if self.harness_config.has("reduced_page") or self.harness_config.has("clean_page"):
            original = self._page_text(processed)
            if self.harness_config.has("reduced_page"):
                processed["axtree_txt"] = filter_interactive_axtree(processed["axtree_txt"])
                if self.flags.obs.use_html:
                    html_type = self.flags.obs.html_type
                    processed[html_type] = filter_interactive_html(processed[html_type])
            if self.harness_config.has("clean_page"):
                processed["axtree_txt"] = clean_axtree(processed["axtree_txt"])
            self.last_observation_stats = prompt_reduction(original, self._page_text(processed))
        # Compare with the previous observation of this episode. Always logged;
        # only shown to the model with --change-note.
        signature = page_signature(processed, self.flags.obs)
        unchanged = (
            self._last_page_signature is not None
            and signature == self._last_page_signature
            and not processed.get("last_action_error")
        )
        self._last_page_signature = signature
        processed["page_unchanged"] = unchanged
        processed["change_note"] = (
            CHANGE_NOTE if unchanged and self.harness_config.change_note == "history" else ""
        )
        return processed

    def _page_text(self, obs: dict) -> str:
        """The page as the main prompt shows it: the AXTree, after the HTML when it is on."""
        axtree = f"AXTree:\n{obs['axtree_txt']}"
        if not self.flags.obs.use_html:
            return axtree
        return f"HTML:\n{obs[self.flags.obs.html_type]}\n\n{axtree}"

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
        source = "page" if self.flags.obs.use_html else "accessibility tree"
        human = HumanMessage(
            f"""Create a short persistent plan for this browser task. Use only the goal and current {source}. Return exactly one <plan>...</plan> block.\n\nGoal:\n{_goal_text(obs['goal_object'])}\n\n{self._page_text(obs)}"""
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
            f"""Review the proposed action against the goal and current observation. Return <decision>accept</decision> or <decision>revise</decision>, followed by exactly one valid <action>...</action>. Even when accepting, repeat the proposed action in the action block.\n\nGoal:\n{_goal_text(obs['goal_object'])}\n\n{self._page_text(obs)}\n\nProposed action:\n{proposed}\n\nAllowed actions:\n{self.action_set.describe(with_long_description=False, with_examples=True)}"""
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
            except (ValueError, TypeError, NameError) as exc:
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

    def _prominent_change_note(self, obs: dict) -> str:
        """--change-note prominent: track actions in a row that left the page unchanged.

        Scroll and key presses can work without changing the page text (scroll
        position and the text cursor are not in the observation), so when they
        look unchanged they neither count nor reset the run.
        """
        if self.harness_config.change_note != "prominent" or not self.actions:
            return ""
        last = self.actions[-1] or ""
        if not obs.get("page_unchanged"):
            self._unchanged_run = []
        elif last.split("(")[0].strip() not in BLIND_SPOT_ACTIONS:
            self._unchanged_run.append(last)
        return prominent_change_note(self._unchanged_run)

    def get_action(self, obs):
        self._truncate_history()
        planning_messages = None
        planning_stats: dict[str, Any] = {}
        if self.harness_config.has("planning") and self.plan == "No plan yet":
            self.plan, planning_messages, planning_stats = self._make_initial_plan(obs)

        extra_parts = [self._base_extra_instructions]
        if self.harness_config.has("planning"):
            extra_parts.append(
                "Follow this persistent episode plan while choosing only the next action. "
                f"Do not rewrite the plan in your response.\n{self.plan}"
            )
        change_note = self._prominent_change_note(obs)
        if change_note:
            extra_parts.append(change_note)
        self.flags.extra_instructions = (
            "\n".join(x for x in extra_parts if x) or self._base_extra_instructions
        )

        if self.harness_config.has("native_tools"):
            proposed, info = self._get_action_native(obs)
        else:
            proposed, info = super().get_action(obs)
        info["stats"].update(planning_stats)
        info["stats"].update(self.last_observation_stats)
        if info.extra_info is None:
            info.extra_info = {}
        extra = info.extra_info
        extra["harness_config"] = self.harness_config.to_dict()
        extra["change_note"] = change_note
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

    def _get_action_native(self, obs):
        """GenericAgent.get_action with native tool calling instead of <action> text.

        The human prompt is GenericAgent's own MainPrompt (same goal, page,
        history, errors and hints) with only the action-list section hidden.
        """
        with tracking.set_tracker() as tracker:
            action, info = self._native_step(obs)
        info["stats"].update(tracker.stats)
        return action, info

    def _native_step(self, obs):
        self.obs_history.append(obs)
        main_prompt = _HarnessMainPrompt(
            action_set=self.action_set,
            obs_history=self.obs_history,
            actions=self.actions,
            memories=self.memories,
            thoughts=self.thoughts,
            previous_plan=self.plan,
            step=self.plan_step,
            flags=self.flags,
        )
        # Keep AgentLab's action section (descriptions, examples, Mac note) and
        # say the actions are called as tools. The <action>-tag examples stay off.
        action_section = main_prompt.action_prompt._prompt
        main_prompt.action_prompt._prompt = action_section.replace(
            "# Action space:\n", "# Action space:\n" + NATIVE_TOOLS_ACTION_NOTE, 1
        )

        max_prompt_tokens, max_trunc_itr = self._get_maxes()
        system_prompt = SystemMessage(dp.SystemPrompt().prompt + NATIVE_TOOLS_SYSTEM_SUFFIX)
        human_prompt = dp.fit_tokens(
            shrinkable=main_prompt,
            max_prompt_tokens=max_prompt_tokens,
            model_name=self.chat_model_args.model_name,
            max_iterations=max_trunc_itr,
            additional_prompts=system_prompt,
        )
        chat_messages = Discussion([system_prompt, human_prompt])

        action = think = None
        tool_calls_log: list[list[dict[str, str]]] = []
        tool_errors: list[str] = []
        attempts = 0
        for _ in range(self.max_retry):
            attempts += 1
            api_messages = [
                {"role": m["role"], "content": str(m)} for m in chat_messages.messages
            ]
            reply = self.chat_llm.call_with_tools(api_messages, self.tools)
            calls, content = reply["tool_calls"], reply["content"].strip()
            tool_calls_log.append(
                [{"name": c.function.name, "arguments": c.function.arguments} for c in calls]
            )
            chat_messages.append(
                AIMessage("\n".join(x for x in [content, describe_tool_calls(calls)] if x))
            )
            try:
                if len(calls) != 1:
                    raise ValueError(f"Call exactly one tool; you called {len(calls)}.")
                action = tool_call_to_action(
                    calls[0].function.name,
                    calls[0].function.arguments,
                    self.action_set,
                    coordinate_mode=self.harness_config.has("coordinates"),
                )
                # "" rather than None, so history never shows the word "None".
                think = content
                break
            except ValueError as exc:
                tool_errors.append(str(exc))
                chat_messages.append(
                    HumanMessage(
                        f"{exc} Answer again: one or two sentences, then exactly one tool call."
                    )
                )

        stats = self.chat_llm.get_stats()
        stats["n_retry"] = attempts - 1 if action is not None else self.max_retry
        stats["busted_retry"] = int(action is None)

        self.actions.append(action)
        self.memories.append(None)
        self.thoughts.append(think)

        info = AgentInfo(
            think=think,
            chat_messages=chat_messages,
            stats=stats,
            extra_info={
                "chat_model_args": asdict(self.chat_model_args),
                "tool_calls": tool_calls_log,
                "tool_errors": tool_errors,
            },
        )
        return action, info

    def reset(self, seed=None):
        super().reset(seed=seed)
        if hasattr(self, "flags"):
            self.flags.extra_instructions = getattr(self, "_base_extra_instructions", None)
        self.last_observation_stats = {}
        self._last_page_signature = None
        self._unchanged_run = []


def make_agent(config: ExperimentConfig, benchmark=None) -> DeepSeekGenericAgent:
    flags = make_prompt_flags(config)
    if benchmark is not None:
        if config.has("leaderboard"):
            apply_benchmark_as_agentlab(flags, benchmark)
            if config.has("coordinates"):
                flags.action.action_set = CoordinateMiniwobActionSetArgs(
                    **vars(flags.action.action_set)
                )
        else:
            apply_benchmark_without_html(flags, benchmark)
    return DeepSeekGenericAgent(config=config, flags=copy.deepcopy(flags))

