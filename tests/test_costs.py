from __future__ import annotations

import logging
from typing import Any, cast

import pytest

import furrow.costs as costs_module
from furrow.config import Usage
from furrow.costs import (
    DEFAULT_PRICING,
    PRICING_SNAPSHOT_DATE,
    ModelPricing,
    estimate_cost,
    price_for_model,
)


def test_default_pricing_covers_the_mainstream_models() -> None:
    for model in (
        "claude-sonnet-4",
        "claude-3-5-sonnet",
        "claude-3-5-haiku",
        "claude-opus-4",
        "gpt-4o",
        "gpt-4o-mini",
    ):
        assert model in DEFAULT_PRICING, model


def test_pricing_snapshot_date_is_a_non_empty_string() -> None:
    assert isinstance(PRICING_SNAPSHOT_DATE, str)
    assert PRICING_SNAPSHOT_DATE.strip()


def test_default_pricing_entries_are_model_pricing_instances() -> None:
    for entry in DEFAULT_PRICING.values():
        assert isinstance(entry, ModelPricing)
        assert entry.input_per_million >= 0
        assert entry.output_per_million >= 0


def test_price_for_model_exact_id() -> None:
    price = price_for_model("gpt-4o-mini")
    assert price is not None
    assert price.input_per_million == 0.15
    assert price.output_per_million == 0.60


def test_price_for_model_exact_id_for_anthropic() -> None:
    price = price_for_model("claude-3-5-haiku")
    assert price is not None
    assert price.input_per_million == 0.80
    assert price.output_per_million == 4.0


def test_price_for_model_dated_id_resolves_through_the_prefix() -> None:
    price = price_for_model("claude-sonnet-4-20250514")
    assert price is not None
    assert price == price_for_model("claude-sonnet-4")
    assert price.input_per_million == 3.0
    assert price.output_per_million == 15.0


def test_price_for_model_uses_the_longest_matching_prefix() -> None:
    # "gpt-4o-mini" is more specific than "gpt-4o" and must win.
    price = price_for_model("gpt-4o-mini-2024-07-18")
    assert price is not None
    assert price == price_for_model("gpt-4o-mini")
    assert price.input_per_million == 0.15


def test_price_for_model_does_not_confuse_gpt_4_1_with_gpt_4_turbo() -> None:
    # "gpt-4.1" normalizes to "gpt-4-1", a string prefix of the dated GPT-4
    # snapshot "gpt-4-1106-preview"; the prefix match needs a boundary.
    price = price_for_model("gpt-4-1106-preview")
    assert price is not None
    assert price == price_for_model("gpt-4")
    assert price.input_per_million == 30.0
    assert price.output_per_million == 60.0


def test_price_for_model_matches_dated_gpt_4_1() -> None:
    price = price_for_model("gpt-4.1-2025-04-14")
    assert price is not None
    assert price == price_for_model("gpt-4.1")


def test_price_for_model_matches_dated_gpt_4_1_mini() -> None:
    price = price_for_model("gpt-4.1-mini-2025-04-14")
    assert price is not None
    assert price == price_for_model("gpt-4.1-mini")


def test_price_for_model_strips_a_provider_prefix() -> None:
    anthropic_price = price_for_model("anthropic/claude-3-5-haiku-20241022")
    assert anthropic_price is not None
    assert anthropic_price == price_for_model("claude-3-5-haiku")

    openai_price = price_for_model("openai/gpt-4o")
    assert openai_price is not None
    assert openai_price == price_for_model("gpt-4o")


def test_price_for_model_unknown_model_returns_none() -> None:
    assert price_for_model("totally-unknown-model") is None
    assert price_for_model("") is None


def test_price_for_model_never_raises() -> None:
    invalid_pricing: dict[str, Any] = {"broken": "not-a-price"}
    assert price_for_model("gpt-4o", invalid_pricing) is not None
    assert price_for_model(None) is None  # type: ignore[arg-type]


def test_price_for_model_overrides_beat_the_built_in_table() -> None:
    overrides = {"gpt-4o-mini": ModelPricing(input_per_million=1.0, output_per_million=2.0)}
    price = price_for_model("gpt-4o-mini", overrides)
    assert price is not None
    assert price.input_per_million == 1.0
    assert price.output_per_million == 2.0


def test_price_for_model_override_adds_a_new_model() -> None:
    overrides = {"my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)}
    price = price_for_model("my-model", overrides)
    assert price is not None
    assert price.input_per_million == 1.0
    assert price.output_per_million == 2.0


def test_estimate_cost_for_a_known_model() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    cost = estimate_cost("gpt-4o-mini", usage)
    assert cost == 0.75


def test_estimate_cost_matches_the_formula() -> None:
    usage = Usage(input_tokens=1000, output_tokens=500, calls=1)
    cost = estimate_cost("claude-3-5-haiku", usage)
    expected = 1000 / 1e6 * 0.80 + 500 / 1e6 * 4.0
    assert cost == round(expected, 6)
    assert cost > 0


def test_estimate_cost_uses_the_overrides() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    overrides = {"my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)}
    assert estimate_cost("my-model", usage, overrides) == 3.0


def test_estimate_cost_unknown_model_is_zero() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    assert estimate_cost("totally-unknown-model", usage) == 0.0


def _warning_records(caplog) -> list:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


def test_estimate_cost_unknown_model_warns_and_returns_zero(caplog, monkeypatch) -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    # Capture via stdlib logging: get_logger returns a structlog logger when
    # structlog is configured elsewhere, so swap in a stdlib logger for the test.
    monkeypatch.setattr(costs_module, "logger", logging.getLogger("furrow.costs.test-unknown"))
    with caplog.at_level(logging.WARNING):
        cost = estimate_cost("totally-unknown-model", usage)
    assert cost == 0.0
    assert _warning_records(caplog)
    assert "totally-unknown-model" in _warning_records(caplog)[0].getMessage()


def test_estimate_cost_known_model_does_not_warn(caplog, monkeypatch) -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    monkeypatch.setattr(costs_module, "logger", logging.getLogger("furrow.costs.test-known"))
    with caplog.at_level(logging.WARNING):
        cost = estimate_cost("gpt-4o-mini", usage)
    assert cost == 0.75
    assert not _warning_records(caplog), "a known model must not warn"


def test_estimate_cost_zero_tokens_is_zero() -> None:
    usage = Usage(input_tokens=0, output_tokens=0, calls=1)
    assert estimate_cost("gpt-4o", usage) == 0.0


def test_estimate_cost_negative_tokens_never_costs_negative() -> None:
    usage = Usage(input_tokens=-1000, output_tokens=-500, calls=1)
    cost = estimate_cost("gpt-4o", usage)
    assert cost >= 0
    assert cost == 0.0


def test_estimate_cost_never_raises() -> None:
    class _Weird:
        input_tokens = None
        output_tokens = "not-a-number"

    assert estimate_cost("gpt-4o", cast(Usage, _Weird())) == 0.0
    assert estimate_cost("gpt-4o", None) == 0.0  # type: ignore[arg-type]


def test_token_count_handles_non_finite_and_huge() -> None:
    from furrow.costs import _token_count

    class _Inf:
        input_tokens = float("inf")

    class _Nan:
        input_tokens = float("nan")

    class _Huge:
        input_tokens = 10**400

    class _Neg:
        input_tokens = -5

    assert _token_count(_Inf(), "input_tokens") == 0.0
    assert _token_count(_Nan(), "input_tokens") == 0.0
    assert _token_count(_Huge(), "input_tokens") == 0.0
    assert _token_count(_Neg(), "input_tokens") == 0.0


def test_model_pricing_rejects_negative_inf_nan() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ModelPricing(input_per_million=-1.0)
    with pytest.raises(ValidationError):
        ModelPricing(output_per_million=float("inf"))
    with pytest.raises(ValidationError):
        ModelPricing(input_per_million=float("nan"))


def test_estimate_cost_model_construct_inf_pricing_is_zero() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    bad = ModelPricing.model_construct(
        input_per_million=float("inf"), output_per_million=float("inf")
    )
    # "x" only exists in overrides with bad pricing -> skipped -> 0.0
    assert estimate_cost("x", usage, {"x": bad}) == 0.0


def test_price_for_model_skips_bad_pricing_falls_back() -> None:
    good = ModelPricing(input_per_million=1.0, output_per_million=2.0)
    bad = ModelPricing.model_construct(input_per_million=float("nan"), output_per_million=1.0)
    overrides = {"m1": good, "m2": bad}
    assert price_for_model("m1", overrides) is good
    assert price_for_model("m2", overrides) is None


def test_price_for_model_cached_default_and_override() -> None:
    # default path
    price = price_for_model("claude-sonnet-4-20250514")
    assert price is not None
    assert price.input_per_million == 3.0
    assert price.output_per_million == 15.0

    # unknown
    assert price_for_model("definitely-unknown-model-xyz") is None

    # provider-prefixed id
    prefixed = price_for_model("anthropic/claude-sonnet-4-20250514")
    assert prefixed is not None
    assert prefixed.input_per_million == 3.0
    assert prefixed.output_per_million == 15.0

    # user override wins
    overrides = {"claude-sonnet-4": ModelPricing(input_per_million=9.0, output_per_million=99.0)}
    overridden = price_for_model("claude-sonnet-4-20250514", overrides)
    assert overridden is not None
    assert overridden.input_per_million == 9.0
    assert overridden.output_per_million == 99.0
