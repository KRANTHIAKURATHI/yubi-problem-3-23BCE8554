import math

import pytest

from src.agent import Quote
from src.config import RiskConfig
from src.invariants import PreTradeRiskGuard


def guard() -> PreTradeRiskGuard:
    return PreTradeRiskGuard(RiskConfig(max_inventory=5.0, max_drawdown=0.1, tick_size=0.01))


def test_guard_separates_locked_and_crossed_quotes_by_a_tick() -> None:
    result = guard().apply(Quote(100.01, 100.00, 1.0, 1.0), 0.0, 0.0, 0.0)
    assert result.quote.ask_price - result.quote.bid_price >= 0.01


@pytest.mark.parametrize(
    ("inventory", "expected_bid", "expected_ask"),
    [(5.0, 0.0, 1.0), (-5.0, 1.0, 0.0), (4.5, 0.5, 1.0), (-4.5, 1.0, 0.5)],
)
def test_inventory_bounds_clamp_sizes(inventory: float, expected_bid: float, expected_ask: float) -> None:
    result = guard().apply(Quote(99.0, 101.0, 1.0, 1.0), inventory, 0.0, 0.0)
    assert result.quote.bid_size == expected_bid
    assert result.quote.ask_size == expected_ask


@pytest.mark.parametrize(
    "quote",
    [
        Quote(float("nan"), 101.0, 1.0, 1.0),
        Quote(99.0, float("inf"), 1.0, 1.0),
        Quote(99.0, 101.0, float("-inf"), 1.0),
        Quote(0.0, 101.0, 1.0, 1.0),
    ],
)
def test_guard_rejects_nonfinite_or_nonpositive_quotes(quote: Quote) -> None:
    with pytest.raises(ValueError):
        guard().apply(quote, 0.0, 0.0, 0.0)


def test_drawdown_breaker_only_keeps_risk_reducing_orders() -> None:
    result = guard().apply(Quote(99.0, 101.0, 2.0, 2.0), 3.0, 80.0, 100.0)
    assert result.halted
    assert result.reason == "max_drawdown"
    assert result.quote.bid_size == 0.0
    assert result.quote.ask_size == 2.0

    flat = guard().apply(Quote(99.0, 101.0, 2.0, 2.0), 0.0, 80.0, 100.0)
    assert flat.quote.bid_size == flat.quote.ask_size == 0.0

    short = guard().apply(Quote(99.0, 101.0, 2.0, 2.0), -3.0, 80.0, 100.0)
    assert short.quote.ask_size == 0.0
    assert short.quote.bid_size == 2.0


def test_guard_rejects_nonfinite_equity_and_negative_sizes() -> None:
    with pytest.raises(ValueError):
        guard().apply(Quote(99.0, 101.0, 1.0, 1.0), 0.0, math.nan, 0.0)
    with pytest.raises(ValueError):
        guard().apply(Quote(99.0, 101.0, -1.0, 1.0), 0.0, 0.0, 0.0)
