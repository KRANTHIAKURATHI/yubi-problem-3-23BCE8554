# Yubi Challenge — Problem 3: Adversarial Market-Making Agent

A deterministic, seeded Python simulator compares an Avellaneda–Stoikov market maker with a constant-spread baseline. The agent consumes rolling signed-flow imbalance, top-of-book order-book imbalance (OBI), volume-bucket VPIN, and signed adverse markout; the immutable pre-trade guard controls quote ordering, inventory, and drawdown behavior.

## Architecture and execution flow

```text
MarketConfig + seed
        |
        v
MarketEnv -- mid / signed flow / depth / fills --> ToxicityEstimator
    |                                               |
    |                                               v
    +-- market regime ----------------------> AvellanedaStoikovMM
                                                    |
                                                    v
                                            PreTradeRiskGuard
                                                    |
                                                    v
                                          guarded quote to MarketEnv
                                                    |
                                                    v
                                         equity, markout, latency metrics
```

`src.main` runs 10,000 total steps per strategy, equally allocated across normal, high-volatility, toxic-flow, and liquidity-drought scenarios. Fill intensity is conditioned on quote distance from the mid when the quote is submitted, rather than the post-move mid, avoiding retroactive dependence of fill odds on the same step's price shock. The benchmark reports net marked-to-market PnL, annualization-free per-run Sharpe, absolute peak-to-trough drawdown, maximum absolute inventory, average per-fill markout PnL, fill count, and quote-generation p50/p95/p99 latency. All simulator randomness comes from NumPy's seeded generator. Results are simulator evidence, not a prediction of live trading performance.

## Run (one command)

From this directory, either command builds/runs tests and the benchmark:

```sh
make run
```

```sh
docker build -t yubi-mm:latest . && docker run --rm yubi-mm:latest
```

The Docker image pins the Python 3.11.11 base image by digest plus NumPy 2.1.3, pytest 8.3.4, and pytest's transitive dependencies. `make test` runs only the test suite. For a smaller local benchmark, use `python -m src.main --steps 1000 --seed 23`.

## Project layout

- `src/config.py`: immutable market, strategy, and risk configuration.
- `src/market_env.py`: top-of-book simulator and stochastic regime/flow generation.
- `src/toxicity.py`: rolling imbalance, volume-bucket VPIN, and signed markout measures.
- `src/agent.py`: Avellaneda–Stoikov strategy and naive comparator.
- `src/invariants.py`: finite-value validation, tick-separated quotes, position limits, and drawdown breaker.
- `src/main.py`: simulation orchestration, metrics, and latency measurement.
- `tests/`: mathematical, risk invariant, and adversarial-regime tests.
