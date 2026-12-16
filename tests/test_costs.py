from __future__ import annotations

import logging

import pytest
import structlog

from furrow.config import Usage
from furrow.costs import (
    DEFAULT_PRICING,
    PRICING_SNAPSHOT_DATE,
    ModelPricing,
    estimate_cost,
    price_for_model,
)
from furrow.logging import configure_logging


@pytest.fixture(autouse=True)
def _configure_structlog_for_testing() -> None:
    """Configure structlog to use stdlib logging so caplog can capture warnings."""
    configure_logging("WARNING")
    # Replace JSONRenderer with a processor that passes through to stdlib logging
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    yield
    # Reset to default configuration after test
    configure_logging("INFO")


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


def test_token_count_handles_non_finite_and_huge() -> None:
    from furrow.costs import _token_count

    class _Inf:
        input_tokens = float("inf")

    class _Nan:
        input_tokens = float("nan")

    class _Huge:
        input_tokens = 10 ** 400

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


def test_price_for_model_warns_and_skips_unparseable_pricing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = ModelPricing(input_per_million=1.0, output_per_million=2.0)
    overrides = {"bad-model": "not-a-price", "good-model": good}
    with caplog.at_level(logging.WARNING, logger="furrow.costs"):
        assert price_for_model("bad-model", overrides) is None
        assert price_for_model("good-model", overrides) is good
    assert "bad-model" in caplog.text
    assert "Ignoring invalid pricing entry" in caplog.text


def test_price_for_model_warns_and_falls_back_for_non_finite_pricing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad = ModelPricing.model_construct(
        input_per_million=float("inf"), output_per_million=1.0
    )
    with caplog.at_level(logging.WARNING, logger="furrow.costs"):
        # Bad override for a default model is skipped, so the built-in
        # snapshot price still applies.
        price = price_for_model("gpt-4o", {"gpt-4o": bad})
    assert price is not None
    assert price.input_per_million == 2.5
    assert "gpt-4o" in caplog.text
    assert "non-finite or negative" in caplog.text


def test_price_for_model_warns_and_skips_negative_and_non_numeric_pricing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    negative = ModelPricing.model_construct(
        input_per_million=-1.0, output_per_million=1.0
    )
    overrides = {
        "neg-model": negative,
        "nan-model": {"input_per_million": "abc", "output_per_million": 1.0},
    }
    with caplog.at_level(logging.WARNING, logger="furrow.costs"):
        assert price_for_model("neg-model", overrides) is None
        assert price_for_model("nan-model", overrides) is None
    assert "neg-model" in caplog.text
    assert "non-finite or negative" in caplog.text
    assert "nan-model" in caplog.text
    assert "Ignoring invalid pricing entry" in caplog.text
