from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from furrow.config import Usage
from furrow.costs import (
    DEFAULT_PRICING,
    PRICING_SNAPSHOT_DATE,
    ModelPricing,
    _token_count,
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
    assert price_for_model("gpt-4o", {"broken": "not-a-price"}) is not None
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

    assert estimate_cost("gpt-4o", _Weird()) == 0.0
    assert estimate_cost("gpt-4o", None) == 0.0  # type: ignore[arg-type]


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


# Malformed token counts follow furrow.llm._usage_count semantics: float()
# conversion (True -> 1), type/value/overflow errors and non-finite values
# yield 0, values are clamped at 0, and int() truncates any fractional part.
_MALFORMED_TOKEN_CASES = [
    ("abc", 0.0),
    ([1], 0.0),
    (2.9, 2.0),
    (-5, 0.0),
    (-1000.5, 0.0),
    (None, 0.0),
    (float("inf"), 0.0),
    (float("-inf"), 0.0),
    (float("nan"), 0.0),
    ("inf", 0.0),
    ("nan", 0.0),
    (10**400, 0.0),
    ("12", 12.0),
    (7, 7.0),
    (True, 1.0),
    (False, 0.0),
]


@pytest.mark.parametrize("raw,expected", _MALFORMED_TOKEN_CASES)
def test_token_count_malformed_values_match_llm_semantics(raw, expected) -> None:
    usage = SimpleNamespace(input_tokens=raw, output_tokens=raw)
    count = _token_count(usage, "input_tokens")
    assert count == expected
    assert math.isfinite(count)


@pytest.mark.parametrize(
    "raw",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
        -5,
        -1000.5,
        10**400,
        "inf",
        "nan",
    ],
)
def test_estimate_cost_nonfinite_negative_and_huge_tokens_is_zero(raw) -> None:
    usage = SimpleNamespace(input_tokens=raw, output_tokens=raw)
    cost = estimate_cost("gpt-4o-mini", usage)  # type: ignore[arg-type]
    assert cost == 0.0
    assert math.isfinite(cost)


def test_estimate_cost_clamps_each_malformed_field_independently() -> None:
    # A malformed input count becomes 0 (as in llm._usage_count) while a
    # well-formed output count still prices normally.
    usage = SimpleNamespace(input_tokens=float("inf"), output_tokens=1_000_000)
    assert estimate_cost("gpt-4o-mini", usage) == 0.6  # type: ignore[arg-type]

    usage = SimpleNamespace(input_tokens=1_000_000, output_tokens=float("nan"))
    assert estimate_cost("gpt-4o-mini", usage) == 0.15  # type: ignore[arg-type]


def test_estimate_cost_truncates_fractional_tokens_like_llm() -> None:
    # 1_999_999.9 truncates to 1_999_999 tokens (not 2.0 after rounding).
    usage = SimpleNamespace(input_tokens=1_999_999.9, output_tokens=0)
    overrides = {"my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)}
    cost = estimate_cost("my-model", usage, overrides)  # type: ignore[arg-type]
    assert cost == 1.999999
    assert math.isfinite(cost)


def test_estimate_cost_huge_finite_tokens_stay_finite() -> None:
    usage = SimpleNamespace(input_tokens=1e308, output_tokens=1e308)
    cost = estimate_cost("gpt-4o-mini", usage)  # type: ignore[arg-type]
    assert math.isfinite(cost)


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_per_million", -1.0),
        ("input_per_million", float("inf")),
        ("input_per_million", float("-inf")),
        ("input_per_million", float("nan")),
        ("output_per_million", -1.0),
        ("output_per_million", float("inf")),
        ("output_per_million", float("-inf")),
        ("output_per_million", float("nan")),
    ],
)
def test_model_pricing_rejects_negative_and_nonfinite_prices(field, value) -> None:
    with pytest.raises(ValidationError):
        ModelPricing(**{field: value})


def test_model_pricing_accepts_zero_and_positive_prices() -> None:
    pricing = ModelPricing(input_per_million=0.0, output_per_million=2.5)
    assert pricing.input_per_million == 0.0
    assert pricing.output_per_million == 2.5
    # Normal pricing still computes correctly.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    assert estimate_cost("my-model", usage, {"my-model": pricing}) == 2.5


@pytest.mark.parametrize(
    "bad_price",
    [float("inf"), float("-inf"), float("nan"), -1.0],
)
def test_estimate_cost_nonfinite_price_bypassing_validation_is_zero(bad_price) -> None:
    # model_construct skips validation; estimate_cost must still never
    # return a non-finite (or negative) amount.
    entry = ModelPricing.model_construct(
        input_per_million=bad_price, output_per_million=bad_price
    )
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, calls=1)
    cost = estimate_cost("my-model", usage, {"my-model": entry})
    assert cost == 0.0
    assert math.isfinite(cost)


def test_estimate_cost_overflowing_product_bypassing_validation_is_zero() -> None:
    entry = ModelPricing.model_construct(input_per_million=1e308, output_per_million=0.0)
    usage = SimpleNamespace(input_tokens=1e308, output_tokens=0)
    cost = estimate_cost("my-model", usage, {"my-model": entry})  # type: ignore[arg-type]
    assert cost == 0.0
    assert math.isfinite(cost)
