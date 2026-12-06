"""A seeded, top-of-book market simulator with stochastic toxic regimes."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from src.config import MarketConfig

Regime = Literal["normal", "high_volatility", "toxic", "liquidity_drought", "mixed"]
FIXED_REGIMES = ("normal", "high_volatility", "toxic", "liquidity_drought")


@dataclass(frozen=True)
class MarketEvent:
    mid_price: float
    signed_volume: float
    volume: float
    regime: str
    bid_depth: float
    ask_depth: float
    fill_side: int
    fill_size: float


class MarketEnv:
    """Simulate a single-instrument LOB top with stochastic market-order flow."""

    def __init__(self, config: MarketConfig, regime: Regime = "mixed") -> None:
        if regime not in (*FIXED_REGIMES, "mixed"):
            raise ValueError(f"unsupported regime: {regime}")
        if config.initial_mid <= 0 or config.tick_size <= 0 or config.dt <= 0 or config.fill_decay <= 0:
            raise ValueError("initial_mid, tick_size, dt, and fill_decay must be positive")
        self.config = config
        self.requested_regime = regime
        self.rng = np.random.default_rng(config.seed)
        self.mid_price = config.initial_mid
        self.regime = self._initial_regime()
        self._momentum = 0
        self._steps = 0

    def _initial_regime(self) -> str:
        if self.requested_regime == "mixed":
            return str(self.rng.choice(FIXED_REGIMES))
        return self.requested_regime

    def _active_regime(self) -> str:
        if self.requested_regime == "mixed":
            if self.rng.random() < self.config.regime_switch_probability:
                self.regime = str(self.rng.choice(FIXED_REGIMES))
        return self.regime

    def step(self, bid_price: float, ask_price: float, bid_size: float, ask_size: float) -> MarketEvent:
        """Advance one step, evolve the mid, and probabilistically execute quotes."""
        regime = self._active_regime()
        volatility_scale = self.config.high_volatility_multiplier if regime == "high_volatility" else 1.0
        if regime == "liquidity_drought":
            volatility_scale *= 1.6
        sigma = self.config.base_volatility * volatility_scale

        flow_rate = self.config.base_flow_rate * (0.25 if regime == "liquidity_drought" else 1.0)
        flow_count = max(1, int(self.rng.poisson(flow_rate)))
        toxic_probability = (
            self.config.informed_flow_probability if regime == "toxic"
            else 0.42 if regime == "mixed"
            else 0.0
        )
        momentum_sign = self._momentum or int(self.rng.choice((-1, 1)))
        if self.rng.random() < toxic_probability:
            flow_sign = momentum_sign
            volume = float(flow_count + self.rng.integers(1, 4))
        else:
            flow_sign = int(self.rng.choice((-1, 1)))
            volume = float(flow_count)

        noise = float(self.rng.normal())
        crash_shock = 0.0
        if regime == "high_volatility" and self.rng.random() < 0.002:
            crash_shock = float(self.rng.choice((-1, 1))) * sigma * 5.0
        informed_return = (
            self.config.toxic_drift * flow_sign
            if regime == "toxic" and self.rng.random() < 0.7
            else 0.0
        )
        log_return = sigma * math.sqrt(self.config.dt) * noise + informed_return + crash_shock
        previous_mid = self.mid_price
        self.mid_price = max(self.config.tick_size, self.mid_price * math.exp(log_return))
        self._momentum = flow_sign if abs(self.mid_price - previous_mid) >= self.config.tick_size else self._momentum

        depth_scale = 0.12 if regime == "liquidity_drought" else 1.0
        depth_jitter = self.rng.uniform(0.7, 1.3, size=2)
        bid_depth = self.config.depth * depth_scale * float(depth_jitter[0])
        ask_depth = self.config.depth * depth_scale * float(depth_jitter[1])

        side = 0
        fill_size = 0.0
        distance = 0.0
        if flow_sign > 0 and ask_size > 0:
            side = -1
            distance = max(0.0, ask_price - previous_mid)
            fill_size = self._fill(ask_size, volume, distance, regime)
        elif flow_sign < 0 and bid_size > 0:
            side = 1
            distance = max(0.0, previous_mid - bid_price)
            fill_size = self._fill(bid_size, volume, distance, regime)

        self._steps += 1
        return MarketEvent(
            mid_price=self.mid_price,
            signed_volume=flow_sign * volume,
            volume=volume,
            regime=regime,
            bid_depth=bid_depth,
            ask_depth=ask_depth,
            fill_side=side if fill_size > 0 else 0,
            fill_size=fill_size,
        )

    def _fill(self, quote_size: float, flow_volume: float, distance: float, regime: str) -> float:
        scale = 0.15 if regime == "liquidity_drought" else 1.0
        chance = math.exp(-self.config.fill_decay * distance)
        if self.rng.random() >= min(1.0, chance * scale):
            return 0.0
        return min(quote_size, flow_volume, self.config.depth * scale)
