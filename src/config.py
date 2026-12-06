"""Typed configuration for the simulator, quoting agent, and safety limits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketConfig:
    seed: int = 17
    initial_mid: float = 100.0
    tick_size: float = 0.01
    dt: float = 1.0
    base_volatility: float = 0.0015
    high_volatility_multiplier: float = 3.5
    informed_flow_probability: float = 0.78
    toxic_drift: float = 0.0015
    base_flow_rate: float = 1.2
    fill_decay: float = 5.0
    depth: float = 100.0
    regime_switch_probability: float = 0.025


@dataclass(frozen=True)
class AgentConfig:
    risk_aversion: float = 0.15
    order_arrival_decay: float = 5.0
    horizon: float = 1_000.0
    base_order_size: float = 1.0
    toxicity_spread_alpha: float = 0.5
    toxicity_skew_alpha: float = 0.1
    volatility_lookback: int = 64


@dataclass(frozen=True)
class RiskConfig:
    max_inventory: float = 10.0
    max_drawdown: float = 0.08
    tick_size: float = 0.01
