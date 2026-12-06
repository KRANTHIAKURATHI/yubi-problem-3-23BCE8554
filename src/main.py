"""Deterministic simulation runner, comparative benchmark, and latency profiler."""

import argparse
from dataclasses import dataclass
import math
import statistics
import sys
import time

import numpy as np

from src.agent import AvellanedaStoikovMM, NaiveBaselineMM, Quote
from src.config import AgentConfig, MarketConfig, RiskConfig
from src.invariants import PreTradeRiskGuard
from src.market_env import FIXED_REGIMES, MarketEnv, Regime
from src.toxicity import ToxicityEstimator


@dataclass(frozen=True)
class RunMetrics:
    net_pnl: float
    sharpe: float
    max_drawdown: float
    max_inventory: float
    markout_pnl: float
    markout_total_pnl: float
    latency_us: tuple[float, float, float]
    fills: int
    latency_samples_ns: tuple[int, ...]


def _percentile_latency(samples_ns: list[int]) -> tuple[float, float, float]:
    values = np.asarray(samples_ns, dtype=np.float64) / 1_000.0
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return float(p50), float(p95), float(p99)


def simulate(
    strategy: str,
    regime: Regime,
    steps: int,
    seed: int,
    market_config: MarketConfig | None = None,
    agent_config: AgentConfig | None = None,
    risk_config: RiskConfig | None = None,
) -> RunMetrics:
    market_config = market_config or MarketConfig(seed=seed)
    agent_config = agent_config or AgentConfig()
    risk_config = risk_config or RiskConfig(tick_size=market_config.tick_size)
    env = MarketEnv(market_config, regime=regime)
    agent = AvellanedaStoikovMM(agent_config) if strategy == "aware" else NaiveBaselineMM(agent_config)
    guard = PreTradeRiskGuard(risk_config)
    estimator = ToxicityEstimator()

    cash = 0.0
    inventory = 0.0
    initial_capital = 100_000.0
    equity_peak = initial_capital
    equity = initial_capital
    max_drawdown = 0.0
    max_inventory = 0.0
    step_returns: list[float] = []
    latency_ns: list[int] = []
    markouts: list[float] = []
    fills = 0
    returns: list[float] = []
    previous_mid = env.mid_price
    for step in range(steps):
        sigma = market_config.base_volatility
        if len(returns) >= 2:
            sigma = max(market_config.base_volatility * 0.25, statistics.pstdev(returns[-agent_config.volatility_lookback:]))
        start = time.perf_counter_ns()
        quote: Quote = agent.quote(
            mid=env.mid_price,
            inventory=inventory,
            sigma=sigma,
            elapsed=float(step),
            toxicity=estimator.toxicity,
            pressure=estimator.pressure,
            tick_size=market_config.tick_size,
        )
        guarded = guard.apply(quote, inventory, equity, equity_peak)
        latency_ns.append(time.perf_counter_ns() - start)

        mid_before = previous_mid
        event = env.step(
            guarded.quote.bid_price,
            guarded.quote.ask_price,
            guarded.quote.bid_size,
            guarded.quote.ask_size,
        )
        if event.fill_size:
            signed_fill = event.fill_side * event.fill_size
            fill_price = guarded.quote.ask_price if event.fill_side < 0 else guarded.quote.bid_price
            cash -= signed_fill * fill_price
            inventory += signed_fill
            fills += 1
            markouts.append(signed_fill * (event.mid_price - fill_price))
        estimator.update(
            event.signed_volume,
            event.volume,
            event.mid_price,
            event.bid_depth,
            event.ask_depth,
        )

        returns.append(math.log(event.mid_price / mid_before) if mid_before > 0 else 0.0)
        previous_mid = event.mid_price
        old_equity = equity
        equity = initial_capital + cash + inventory * event.mid_price
        step_returns.append(equity - old_equity)
        equity_peak = max(equity_peak, equity)
        max_drawdown = max(max_drawdown, equity_peak - equity)
        max_inventory = max(max_inventory, abs(inventory))

    pnl_std = float(np.std(step_returns, ddof=1)) if len(step_returns) > 1 else 0.0
    sharpe = (float(np.mean(step_returns)) / pnl_std * math.sqrt(steps)) if pnl_std > 1e-12 else 0.0
    return RunMetrics(
        net_pnl=equity - initial_capital,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        max_inventory=max_inventory,
        markout_pnl=float(np.mean(markouts)) if markouts else 0.0,
        markout_total_pnl=float(sum(markouts)),
        latency_us=_percentile_latency(latency_ns),
        fills=fills,
        latency_samples_ns=tuple(latency_ns),
    )


def run_benchmark(steps: int = 10_000, seed: int = 17) -> dict[str, RunMetrics]:
    if steps < len(FIXED_REGIMES):
        raise ValueError(f"steps must be at least {len(FIXED_REGIMES)}")
    per_regime = [steps // len(FIXED_REGIMES)] * len(FIXED_REGIMES)
    for index in range(steps % len(FIXED_REGIMES)):
        per_regime[index] += 1

    results: dict[str, RunMetrics] = {}
    for strategy in ("aware", "naive"):
        all_runs = [
            simulate(strategy, regime, count, seed + index)
            for index, (regime, count) in enumerate(zip(FIXED_REGIMES, per_regime))
        ]
        latency_samples = tuple(sample for run in all_runs for sample in run.latency_samples_ns)
        latency = _percentile_latency(list(latency_samples))
        total_fills = sum(run.fills for run in all_runs)
        total_markout = sum(run.markout_total_pnl for run in all_runs)
        results[strategy] = RunMetrics(
            net_pnl=sum(run.net_pnl for run in all_runs),
            sharpe=float(np.mean([run.sharpe for run in all_runs])),
            max_drawdown=max(run.max_drawdown for run in all_runs),
            max_inventory=max(run.max_inventory for run in all_runs),
            markout_pnl=total_markout / total_fills if total_fills else 0.0,
            markout_total_pnl=total_markout,
            latency_us=latency,
            fills=total_fills,
            latency_samples_ns=latency_samples,
        )
    return results


def _print_table(results: dict[str, RunMetrics], steps: int, seed: int) -> None:
    print(f"\nYubi Problem 3 benchmark | {steps:,} steps/strategy | seed={seed} | Python {sys.version.split()[0]}")
    print(f"{'Agent':<15} {'Net PnL':>11} {'Sharpe':>9} {'Max DD':>10} {'Max |Inv|':>10} {'Markout':>11} {'Fills':>8} {'p50 us':>9} {'p95 us':>9} {'p99 us':>9}")
    for name, metrics in results.items():
        p50, p95, p99 = metrics.latency_us
        print(
            f"{name:<15} {metrics.net_pnl:>11.4f} {metrics.sharpe:>9.3f} "
            f"{metrics.max_drawdown:>10.4f} {metrics.max_inventory:>10.2f} "
            f"{metrics.markout_pnl:>11.5f} {metrics.fills:>8d} "
            f"{p50:>9.2f} {p95:>9.2f} {p99:>9.2f}"
        )
    print("\nRegimes: normal, high_volatility, toxic, liquidity_drought (equal step allocation).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000, help="total steps per strategy across four regimes")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    results = run_benchmark(args.steps, args.seed)
    _print_table(results, args.steps, args.seed)


if __name__ == "__main__":
    main()
