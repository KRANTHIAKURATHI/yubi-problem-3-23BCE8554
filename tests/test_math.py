import pytest

from src.agent import AvellanedaStoikovMM, base_half_spread, reservation_price
from src.config import AgentConfig
from src.toxicity import ToxicityEstimator


def test_reservation_price_matches_avellaneda_stoikov_equation() -> None:
    actual = reservation_price(mid=100.0, inventory=2.0, gamma=0.2, sigma=0.1, remaining=5.0)
    assert actual == pytest.approx(99.98)


def test_base_spread_increases_with_variance_and_horizon() -> None:
    floor = base_half_spread(0.2, 0.0, 5.0, 4.0)
    higher_variance = base_half_spread(0.2, 0.1, 5.0, 4.0)
    longer_horizon = base_half_spread(0.2, 0.1, 10.0, 4.0)
    assert floor < higher_variance < longer_horizon


def test_toxicity_widens_quotes_and_quotes_remain_tick_separated() -> None:
    agent = AvellanedaStoikovMM(AgentConfig())
    clean = agent.quote(100.0, 0.0, 0.01, 10.0, 0.0, 0.0, 0.01)
    toxic = agent.quote(100.0, 0.0, 0.01, 10.0, 1.0, 0.5, 0.01)
    assert toxic.ask_price - toxic.bid_price > clean.ask_price - clean.bid_price
    assert toxic.ask_price - toxic.bid_price >= 0.01


def test_quote_horizon_boundary_does_not_reverse_or_collapse_spread() -> None:
    agent = AvellanedaStoikovMM(AgentConfig(horizon=10.0))
    at_horizon = agent.quote(100.0, 2.0, 0.02, 10.0, 0.0, 0.0, 0.01)
    past_horizon = agent.quote(100.0, 2.0, 0.02, 100.0, 0.0, 0.0, 0.01)
    assert at_horizon == past_horizon


def test_vpin_and_toxicity_are_bounded_and_rise_with_one_sided_flow() -> None:
    estimator = ToxicityEstimator(window=8, bucket_volume=4.0)
    for index in range(20):
        estimator.update(2.0, 2.0, 100.0 + index * 0.01, 30.0, 10.0)
        assert 0.0 <= estimator.vpin <= 1.0
        assert 0.0 <= estimator.toxicity <= 1.0
        assert 0.0 <= estimator.obi <= 1.0
    assert estimator.vpin == pytest.approx(1.0)
    assert estimator.toxicity > 0.5
