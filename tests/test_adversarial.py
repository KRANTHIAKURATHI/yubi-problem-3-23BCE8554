import math

import pytest

from src.config import MarketConfig
from src.market_env import MarketEnv
from src.main import simulate


@pytest.mark.parametrize("seed", [3, 17, 91])
def test_toxicity_aware_agent_outperforms_naive_in_toxic_flow(seed: int) -> None:
    market = MarketConfig(seed=seed, base_volatility=0.002, toxic_drift=0.002)
    aware = simulate("aware", "toxic", 700, seed, market_config=market)
    naive = simulate("naive", "toxic", 700, seed, market_config=market)
    assert aware.net_pnl > naive.net_pnl


def test_risk_guard_caps_inventory_during_high_volatility_and_flash_shocks() -> None:
    market = MarketConfig(seed=29, base_volatility=0.008, high_volatility_multiplier=5.0)
    env = MarketEnv(market, regime="high_volatility")
    largest_log_return = 0.0
    previous_mid = env.mid_price
    for _ in range(1_000):
        event = env.step(99.0, 101.0, 0.0, 0.0)
        largest_log_return = max(largest_log_return, abs(math.log(event.mid_price / previous_mid)))
        previous_mid = event.mid_price
    assert largest_log_return > 0.1

    metrics = simulate("aware", "high_volatility", 1_000, 29, market_config=market)
    assert metrics.max_inventory <= 10.0
    assert metrics.max_drawdown >= 0.0


def test_liquidity_drought_keeps_quotes_and_metrics_finite() -> None:
    metrics = simulate("aware", "liquidity_drought", 500, 101)
    assert metrics.max_inventory <= 10.0
    assert metrics.fills >= 0
    assert all(value == value and abs(value) < float("inf") for value in metrics.latency_us)
