from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import openai
from openai import OpenAI

from agentlab.llm import tracking
from agentlab.llm.base_api import AbstractChatModel, BaseModelArgs
from agentlab.llm.llm_utils import AIMessage

from .config import ModelConfig

logger = logging.getLogger(__name__)


@dataclass
class DeepSeekModelArgs(BaseModelArgs):
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    timeout_seconds: float = 180.0
    max_retries: int = 4
    retry_initial_seconds: float = 2.0
    retry_max_seconds: float = 30.0
    thinking: str = "disabled"
    input_price_per_million: float = 0.30
    cached_input_price_per_million: float = 0.006
    output_price_per_million: float = 1.20
    client_factory: Callable[..., Any] | None = None

    @classmethod
    def from_config(cls, config: ModelConfig) -> "DeepSeekModelArgs":
        return cls(
            model_name=config.model,
            max_total_tokens=config.max_total_tokens,
            max_input_tokens=config.max_input_tokens,
            max_new_tokens=config.max_output_tokens,
            temperature=config.temperature,
            vision_support=False,
            base_url=config.base_url,
            api_key_env=config.api_key_env,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
            retry_initial_seconds=config.retry_initial_seconds,
            retry_max_seconds=config.retry_max_seconds,
            thinking=config.thinking,
            input_price_per_million=config.input_price_per_million,
            cached_input_price_per_million=config.cached_input_price_per_million,
            output_price_per_million=config.output_price_per_million,
        )

    def make_model(self) -> "DeepSeekChatModel":
        return DeepSeekChatModel(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=os.getenv(self.api_key_env),
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            retry_initial_seconds=self.retry_initial_seconds,
            retry_max_seconds=self.retry_max_seconds,
            thinking=self.thinking,
            input_price_per_million=self.input_price_per_million,
            cached_input_price_per_million=self.cached_input_price_per_million,
            output_price_per_million=self.output_price_per_million,
            client_factory=self.client_factory,
        )


class DeepSeekChatModel(AbstractChatModel):
    """AgentLab-compatible adapter for DeepSeek's OpenAI-compatible endpoint."""

    RETRIABLE = (
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.InternalServerError,
    )

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        api_key: str | None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_seconds: float = 180,
        max_retries: int = 4,
        retry_initial_seconds: float = 2,
        retry_max_seconds: float = 30,
        thinking: str = "disabled",
        input_price_per_million: float = 0.30,
        cached_input_price_per_million: float = 0.006,
        output_price_per_million: float = 1.20,
        client_factory: Callable[..., Any] | None = None,
    ):
        if thinking not in ("disabled", "enabled"):
            raise ValueError("thinking must be 'disabled' or 'enabled'")
        self.thinking = thinking
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_initial_seconds = retry_initial_seconds
        self.retry_max_seconds = retry_max_seconds
        factory = client_factory or OpenAI
        self.client = factory(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,  # one bounded retry policy, implemented below
        )
        self.input_price = input_price_per_million / 1_000_000
        self.cached_input_price = cached_input_price_per_million / 1_000_000
        self.output_price = output_price_per_million / 1_000_000
        self.last_stats: dict[str, Any] = {}
        self.total_stats = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "calls": 0}

    @staticmethod
    def _usage_value(usage: Any, key: str, default: int = 0) -> int:
        if usage is None:
            return default
        if isinstance(usage, dict):
            return int(usage.get(key, default) or default)
        return int(getattr(usage, key, default) or default)

    @classmethod
    def _cached_tokens(cls, usage: Any) -> int:
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else getattr(
            usage, "prompt_tokens_details", None
        )
        if details is None:
            return 0
        if isinstance(details, dict):
            return int(details.get("cached_tokens", 0) or 0)
        return int(getattr(details, "cached_tokens", 0) or 0)

    def __call__(self, messages: list[dict], n_samples: int = 1, temperature=None) -> dict:
        if n_samples != 1:
            raise ValueError("The baseline only supports one completion per decision")
        response = self._create(messages, temperature=temperature)
        content = response.choices[0].message.content
        if not content:
            raise ValueError("DeepSeek response had empty content")
        return AIMessage(content)

    def call_with_tools(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        """One native tool-calling request; returns the reply text and tool calls.

        Uses tool_choice="auto": with "required", DeepSeek returns the call but no
        reasoning text (checked 2026-11-24), and "required" is rejected in thinking
        mode. The agent retries any reply that has no tool call.
        """
        response = self._create(messages, tools=tools, tool_choice="auto")
        message = response.choices[0].message
        return {
            "content": message.content or "",
            "tool_calls": list(getattr(message, "tool_calls", None) or []),
        }

    def _create(self, messages: list[dict], temperature=None, **extra: Any):
        """Send one request with bounded retries, then record usage and cost."""
        request_temperature = self.temperature if temperature is None else temperature
        started = time.perf_counter()
        response = None
        errors: list[str] = []
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=list(messages),
                    temperature=request_temperature,
                    max_tokens=self.max_tokens,
                    stream=False,
                    extra_body={"thinking": {"type": self.thinking}},
                    **extra,
                )
                break
            except self.RETRIABLE as exc:
                errors.append(type(exc).__name__)
                if attempt + 1 >= self.max_retries:
                    raise
                delay = min(
                    self.retry_initial_seconds * (2**attempt), self.retry_max_seconds
                )
                logger.warning(
                    "DeepSeek request failed (%s), retrying in %.1fs (%d/%d)",
                    type(exc).__name__, delay, attempt + 1, self.max_retries,
                )
                time.sleep(delay)

        if response is None:
            raise RuntimeError("DeepSeek returned no response")
        usage = response.usage
        input_tokens = self._usage_value(usage, "prompt_tokens")
        output_tokens = self._usage_value(usage, "completion_tokens")
        cached_tokens = min(self._cached_tokens(usage), input_tokens)
        uncached_tokens = input_tokens - cached_tokens
        cost = (
            uncached_tokens * self.input_price
            + cached_tokens * self.cached_input_price
            + output_tokens * self.output_price
        )
        self.last_stats = {
            "n_retry_llm": len(errors),
            "api_latency_seconds": time.perf_counter() - started,
            "api_input_tokens": input_tokens,
            "api_cached_input_tokens": cached_tokens,
            "api_output_tokens": output_tokens,
            "api_cost": cost,
            "api_model": getattr(response, "model", self.model_name),
            "api_response_id": getattr(response, "id", None),
            "api_system_fingerprint": getattr(response, "system_fingerprint", None),
            "api_error_types": errors,
        }
        self.total_stats["input_tokens"] += input_tokens
        self.total_stats["output_tokens"] += output_tokens
        self.total_stats["cost"] += cost
        self.total_stats["calls"] += 1

        if hasattr(tracking.TRACKER, "instance") and isinstance(
            tracking.TRACKER.instance, tracking.LLMTracker
        ):
            tracking.TRACKER.instance(input_tokens, output_tokens, cost)
        return response

    def get_stats(self) -> dict[str, Any]:
        return dict(self.last_stats)
