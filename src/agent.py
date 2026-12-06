"""Avellaneda-Stoikov quoting with inventory and measured-toxicity adjustments."""

from dataclasses import dataclass
import math

from src.config import AgentConfig


@dataclass(frozen=True)
class Quote:
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float


def reservation_price(mid: float, inventory: float, gamma: float, sigma: float, remaining: float) -> float:
    """Avellaneda-Stoikov reservation price, with non-negative remaining horizon."""
    if gamma <= 0 or sigma < 0 or remaining < 0:
        raise ValueError("gamma must be positive; sigma and remaining must be non-negative")
    return mid - inventory * gamma * sigma**2 * remaining


def base_half_spread(gamma: float, sigma: float, remaining: float, kappa: float) -> float:
    """Compute the A-S half-spread, rejecting invalid model parameters."""
    if gamma <= 0 or sigma < 0 or remaining < 0 or kappa <= 0:
        raise ValueError("gamma and kappa must be positive; sigma and remaining non-negative")
    return 0.5 * gamma * sigma**2 * remaining + math.log1p(gamma / kappa) / gamma


class AvellanedaStoikovMM:
    def __init__(self, config: AgentConfig) -> None:
        if config.risk_aversion <= 0 or config.order_arrival_decay <= 0:
            raise ValueError("risk aversion and order arrival decay must be positive")
        self.config = config

    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        elapsed: float,
        toxicity: float,
        pressure: float,
        tick_size: float,
    ) -> Quote:
        if not all(math.isfinite(x) for x in (mid, inventory, sigma, elapsed, toxicity, pressure, tick_size)):
            raise ValueError("quote inputs must be finite")
        if mid <= 0 or sigma < 0 or tick_size <= 0:
            raise ValueError("mid and tick size must be positive; sigma non-negative")
        if not 0 <= toxicity <= 1:
            raise ValueError("toxicity must be in [0, 1]")
        remaining = max(0.0, self.config.horizon - elapsed)
        center = reservation_price(mid, inventory, self.config.risk_aversion, sigma, remaining)
        spread = base_half_spread(
            self.config.risk_aversion, sigma, remaining, self.config.order_arrival_decay
        ) + self.config.toxicity_spread_alpha * toxicity
        center += self.config.toxicity_skew_alpha * toxicity * max(-1.0, min(1.0, pressure))

        bid = math.floor((center - spread) / tick_size) * tick_size
        ask = math.ceil((center + spread) / tick_size) * tick_size
        if ask - bid < tick_size:
            ask = bid + tick_size
        bid = max(tick_size, bid)
        ask = max(bid + tick_size, ask)
        return Quote(bid, ask, self.config.base_order_size, self.config.base_order_size)


class NaiveBaselineMM:
    """Inventory-only baseline with constant spread and no toxicity inputs."""

    def __init__(self, config: AgentConfig, half_spread: float = 0.04) -> None:
        self.config = config
        self.half_spread = half_spread

    def quote(
        self,
        mid: float,
        inventory: float,
        sigma: float,
        elapsed: float,
        toxicity: float,
        pressure: float,
        tick_size: float,
    ) -> Quote:
        del sigma, elapsed, toxicity, pressure
        center = mid - inventory * self.config.risk_aversion * tick_size
        bid = math.floor((center - self.half_spread) / tick_size) * tick_size
        ask = math.ceil((center + self.half_spread) / tick_size) * tick_size
        return Quote(max(tick_size, bid), max(bid + tick_size, ask), self.config.base_order_size, self.config.base_order_size)
