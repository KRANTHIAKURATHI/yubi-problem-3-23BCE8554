"""Immutable pre-trade risk guard for quote validation and inventory control."""

from dataclasses import dataclass
import math

from src.agent import Quote
from src.config import RiskConfig


@dataclass(frozen=True)
class GuardResult:
    quote: Quote
    halted: bool
    reason: str | None = None


@dataclass(frozen=True)
class PreTradeRiskGuard:
    config: RiskConfig

    def __post_init__(self) -> None:
        if self.config.max_inventory <= 0 or self.config.max_drawdown <= 0 or self.config.tick_size <= 0:
            raise ValueError("risk limits and tick size must be positive")

    def apply(self, quote: Quote, inventory: float, equity: float, peak_equity: float) -> GuardResult:
        values = (
            quote.bid_price, quote.ask_price, quote.bid_size, quote.ask_size,
            inventory, equity, peak_equity,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("quote, inventory, and equity values must be finite")
        if quote.bid_price <= 0 or quote.ask_price <= 0:
            raise ValueError("quote prices must be positive")
        if quote.bid_size < 0 or quote.ask_size < 0:
            raise ValueError("quote sizes must be non-negative")

        bid = quote.bid_price
        ask = quote.ask_price
        if ask - bid < self.config.tick_size:
            center = (bid + ask) / 2.0
            bid = max(self.config.tick_size, center - self.config.tick_size / 2.0)
            ask = max(bid + self.config.tick_size, center + self.config.tick_size / 2.0)

        bid_size = min(quote.bid_size, max(0.0, self.config.max_inventory - inventory))
        ask_size = min(quote.ask_size, max(0.0, self.config.max_inventory + inventory))
        drawdown = max(0.0, peak_equity - equity) / max(abs(peak_equity), 1e-12)
        halted = drawdown > self.config.max_drawdown
        reason = None
        if halted:
            reason = "max_drawdown"
            if inventory > 0:
                bid_size = 0.0
                ask_size = min(ask_size, inventory)
            elif inventory < 0:
                ask_size = 0.0
                bid_size = min(bid_size, abs(inventory))
            else:
                bid_size = 0.0
                ask_size = 0.0

        safe_quote = Quote(bid, ask, bid_size, ask_size)
        if not safe_quote.bid_price < safe_quote.ask_price:
            raise RuntimeError("risk guard failed to enforce a strictly ordered market")
        return GuardResult(safe_quote, halted, reason)
