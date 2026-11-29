"""Tests for triage/providers.py. No network: the Anthropic client is a stub."""

from types import SimpleNamespace

import pytest

from triage.providers import (
    AnthropicProvider,
    FakeProvider,
    ProviderError,
    cost_usd,
    model_from_env,
)

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


class StubMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def stub_client(text='{"x": 1}', stop_reason="end_turn", model="claude-opus-5-5"):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(input_tokens=1_000, output_tokens=2_000),
        model=model,
        _request_id="req_test",
    )
    messages = StubMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def call(provider, model="claude-opus-5-5", **kw):
    return provider.complete_json(system="sys", user="hi", schema=SCHEMA, model=model, **kw)


# --- AnthropicProvider ----------------------------------------------------------


def test_returns_parsed_json_usage_and_cost():
    client, _ = stub_client()
    result = call(AnthropicProvider(client))
    assert result.data == {"x": 1}
    assert result.usage.input_tokens == 1_000
    assert result.usage.cost_usd == pytest.approx((1_000 * 4 + 2_000 * 20) / 1_000_000)


def test_sends_schema_and_effort():
    client, messages = stub_client()
    call(AnthropicProvider(client), effort="medium")
    assert messages.kwargs["output_config"] == {
        "format": {"type": "json_schema", "schema": SCHEMA},
        "effort": "medium",
    }
    assert messages.kwargs["system"] == "sys"


def test_refusal_fallback_on_for_opus():
    client, messages = stub_client()
    call(AnthropicProvider(client), model="claude-opus-5-5")
    assert messages.kwargs["fallbacks"] == "default"
    assert messages.kwargs["betas"] == ["server-side-fallback-2026-07-01"]


def test_no_fallback_for_haiku():
    # Claude Haiku 5.5 has no server-side fallback.
    client, messages = stub_client(model="claude-haiku-5-5")
    call(AnthropicProvider(client), model="claude-haiku-5-5")
    assert "fallbacks" not in messages.kwargs


def test_fallback_can_be_turned_off():
    client, messages = stub_client()
    call(AnthropicProvider(client, use_fallbacks=False))
    assert "fallbacks" not in messages.kwargs


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"stop_reason": "refusal"}, "refused"),
        ({"stop_reason": "max_tokens"}, "max_tokens"),
        ({"text": "not json"}, "not valid JSON"),
    ],
)
def test_failures_raise_provider_error(kwargs, fragment):
    client, _ = stub_client(**kwargs)
    with pytest.raises(ProviderError, match=fragment):
        call(AnthropicProvider(client))


def test_cost_unknown_model_is_none():
    assert cost_usd("some-other-model", 100, 100) is None


# --- FakeProvider ------------------------------------------------------------------


def test_fake_provider_scripts_answers_and_records_calls():
    fake = FakeProvider([{"x": 1}, ProviderError("boom")])
    assert call(fake).data == {"x": 1}
    with pytest.raises(ProviderError, match="boom"):
        call(fake)
    assert len(fake.calls) == 2
    assert fake.calls[0].user == "hi"


def test_fake_provider_runs_out():
    with pytest.raises(ProviderError, match="no scripted responses"):
        call(FakeProvider([]))


# --- Config ---------------------------------------------------------------------------


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("GENERATOR_MODEL", "claude-opus-5-5")
    assert model_from_env("GENERATOR_MODEL") == "claude-opus-5-5"


def test_model_from_env_missing(monkeypatch):
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)
    with pytest.raises(ProviderError, match="GENERATOR_MODEL is not set"):
        model_from_env("GENERATOR_MODEL")
