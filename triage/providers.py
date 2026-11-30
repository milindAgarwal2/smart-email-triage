"""LLM providers (PLAN.md §4.10).

Every provider has one method:

    complete_json(system=..., user=..., schema=..., model=...) -> JsonResult

It returns JSON that matches `schema`, or raises ProviderError. Callers treat
any ProviderError as "fall back to needs_human" (hard rule #4).

- AnthropicProvider: calls Claude with structured outputs (the API guarantees
  the JSON matches the schema) and records token usage and cost.
- FakeProvider: returns scripted answers; used by tests (no key, no cost).

Model ids come from .env / environment, never from code (CLAUDE.md).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic


class ProviderError(Exception):
    """The provider failed: API error, refusal, truncation or invalid JSON."""


# US$ per million tokens (input, output). Source: Anthropic API pricing,
# first-party rates, cached 2026-11-03. Unknown model -> cost reported as None.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
}

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
# Claude Haiku 5.5 has no server-side fallback.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODEL_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0


@dataclass(frozen=True)
class JsonResult:
    data: dict[str, Any]
    usage: Usage
    model: str  # the model that actually answered (may differ after a fallback)


class Provider(Protocol):
    def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        model: str,
        max_tokens: int = 16_000,
        effort: str | None = None,
    ) -> JsonResult: ...


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def model_from_env(var: str) -> str:
    """Read a model id (e.g. GENERATOR_MODEL) from the environment."""
    value = os.environ.get(var, "").strip()
    if not value:
        raise ProviderError(f"{var} is not set; add it to .env (see .env.example)")
    return value


def classifier_from_env() -> tuple[AnthropicProvider, str]:
    """Claude for the classifier: needs ANTHROPIC_API_KEY and CLASSIFIER_MODEL.

    Raises ProviderError with a clear message if either is missing.
    """
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise ProviderError(
            "ANTHROPIC_API_KEY is not set; add it to .env, or use --rules-only (no key, $0)"
        )
    model = model_from_env("CLASSIFIER_MODEL")
    return AnthropicProvider(), model


def load_env() -> None:
    """Load .env into the environment (CLI entry points only, never in tests)."""
    from dotenv import load_dotenv

    load_dotenv(override=False)


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class AnthropicProvider:
    """Claude via the official SDK, with structured outputs."""

    def __init__(self, client: Any | None = None, use_fallbacks: bool = True) -> None:
        # The client reads ANTHROPIC_API_KEY from the environment.
        self._client = client if client is not None else anthropic.Anthropic()
        self._use_fallbacks = use_fallbacks

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        model: str,
        max_tokens: int = 16_000,
        effort: str | None = None,
    ) -> JsonResult:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output_config["effort"] = effort
        extra: dict[str, Any] = {}
        if self._use_fallbacks and model.startswith(_FALLBACK_MODEL_PREFIXES):
            # If the model declines, the API re-runs the request on a fallback model.
            extra = {"betas": [_FALLBACK_BETA], "fallbacks": "default"}

        try:
            response = self._client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
                **extra,
            )
        except anthropic.APIError as err:
            raise ProviderError(f"Anthropic API error: {err}") from err

        if response.stop_reason == "refusal":
            raise ProviderError(f"model refused the request (request_id={response._request_id})")
        if response.stop_reason == "max_tokens":
            raise ProviderError("response was cut off at max_tokens")

        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise ProviderError("response has no text block")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise ProviderError(f"response is not valid JSON: {err}") from err

        usage = response.usage
        return JsonResult(
            data=data,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=cost_usd(response.model, usage.input_tokens, usage.output_tokens),
            ),
            model=response.model,
        )


# ---------------------------------------------------------------------------
# Fake (tests)
# ---------------------------------------------------------------------------


@dataclass
class FakeCall:
    system: str
    user: str
    schema: dict[str, Any]
    model: str
    effort: str | None


@dataclass
class FakeProvider:
    """Returns scripted answers in order. An Exception in the script is raised."""

    responses: list[dict[str, Any] | Exception]
    calls: list[FakeCall] = field(default_factory=list)

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        model: str,
        max_tokens: int = 16_000,
        effort: str | None = None,
    ) -> JsonResult:
        self.calls.append(FakeCall(system, user, schema, model, effort))
        if not self.responses:
            raise ProviderError("FakeProvider: no scripted responses left")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return JsonResult(data=item, usage=Usage(10, 20, 0.0), model=model)
