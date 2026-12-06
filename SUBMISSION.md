Submission Header: Problem 3 - Adversarial Market-Making Agent
Candidate Name: A.KRANTHI KUMAR
Institution & Roll Identifier: [Vellore Institute of Technology-AP | 23BCE8554]
GitHub Repository Link: https://github.com/KRANTHIAKURATHI/yubi-problem-3-23BCE8554
Target Commit Hash: d175032e6dc8cbbad0b869b8dfdcf2ad4f14df33

## 1. Problem Definition
Build a deterministic, testable market maker that earns spread while reducing inventory risk and susceptibility to informed flow. The simulator covers normal, high-volatility, toxic-flow, and liquidity-drought regimes; its results are controlled experiments, not live-market claims.

## 2. Solution Approach with usecase
1. A seeded simulator updates the mid, regime, depth, and signed market flow.
2. The estimator updates flow imbalance, volume-bucket VPIN, and adverse price drift.
3. The Avellaneda–Stoikov agent skews for inventory and widens/skews quotes with measured toxicity.
4. A separate risk guard validates and clamps every quote before simulated execution.
5. CLI output compares the aware agent with a constant-spread, inventory-skewed baseline.

The explicit baseline supports reproducible comparison. A small dependency footprint and transparent rules were chosen over opaque learned policies; the trade-off is that calibrated flow signals require realistic out-of-sample market data.

## 3. User Interface Design wherever applicable
The CLI prints a structured fixed-column comparison with PnL, Sharpe, drawdown, inventory, markout, fills, and p50/p95/p99 quote latency. `make run` executes tests and the 10,000-step multi-regime benchmark; Docker provides the same flow.

## 4. System Architecture & Technical Approach
Reservation price is `r = s - q γ σ² (T-t)` and base half-spread is `δ = 0.5 γ σ² (T-t) + ln(1+γ/κ)/γ`; remaining horizon is clamped at zero. Toxicity is bounded in `[0,1]`, combining VPIN, absolute rolling signed-flow imbalance, top-of-book OBI, and signed adverse markout. It widens both sides and skews the quote center. Python dataclasses hold immutable configuration/quotes; bounded deques track rolling data; NumPy provides seeded randomness, volatility statistics, and latency percentiles.

## 5. Invariants, Concurrency & Edge Conditions
Before execution, the guard rejects non-finite/non-positive prices and non-finite account state, separates locked/crossed quotes by at least one tick, clamps order sizes to `|inventory| ≤ Qmax`, and, beyond the drawdown limit, permits only inventory-reducing orders. Tests cover cap boundaries, drawdown with positive/negative/zero inventory, malformed values, formula parity, VPIN bounds, and adversarial regimes. The single-instrument runner is sequential and deterministic per seed; parallel order submission is intentionally not modeled.

## 6. Empirical Benchmarks & Performance Metrics
Command: `docker run --rm yubi-mm:latest`; Python 3.11.11, NumPy 2.1.3, seed 17, initial mid 100, tick 0.01, 2,500 steps/regime, no external data, fees, or network costs. Aware: PnL +440.5424, mean regime Sharpe +1.316, max drawdown 170.1155, max inventory 10, mean per-fill markout +0.28021, 1,441 fills, latency p50/p95/p99 23.05/42.60/82.58 μs. Naive: PnL -433.4650, Sharpe -1.587, max drawdown 569.3303, max inventory 10, markout +0.01858, 5,711 fills, latency 20.60/38.00/57.73 μs. An additional 50-seed sweep (0–49; 10,000 steps per seed) had positive PnL and mean regime Sharpe in all 50 aware-agent runs; it is a finite simulator sample, not a live-performance guarantee.

## 7. Trade-Off Analysis & Scalability Limits
The transparent scalar simulator favors auditability over exchange-level queue priority, fees, and calibrated order-book depth. A Python loop, per-step timing, and per-step return storage dominate at 10× throughput; use vectorized market-event generation, a compiled execution kernel, sampled latency instrumentation, and streaming metrics. Multi-asset expansion needs isolated per-symbol state plus a portfolio-level risk allocator and shared exposure limits; these are not claimed as implemented.

## 8. AI Assistance Audit Log (Mandatory)
AI assistant: GitHub Copilot SDK in VS Code. Initial generated fill logic divided quote distance by tick size inside the exponential, making typical spreads almost unfillable; the failed toxic-flow comparisons showed only two fills in 700 steps. I corrected the dimensional mismatch to `exp(-κ × price_distance)` and added observed-fill metrics. Initial markout logic also reversed the sign of signed flow; diagnosis showed informed buys followed by upward price moves were scored as non-toxic. The sign now measures flow-direction continuation, and the tests/benchmark were rerun. Horizon is clamped at zero and directly tested at and after expiry.
