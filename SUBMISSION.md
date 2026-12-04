**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [Repository URL]  
**Target Commit Hash:** [Exact 7-to-40 character SHA]

## 1. Problem Definition
Fixed-income platforms require deterministic, sub-millisecond bond valuation across heterogeneous term sheets, market conventions, yield curves, and investor demand schedules. Naive floating-point pricing engines fail silently on day-count boundary rules (`ACT/ACT ICMA` irregular stubs, `30/360 US` February EOM), weekend payment lags, non-convergent YTM solves under negative/distressed yields, non-deterministic parallel reductions, or omit primary-issuance demand elasticity.

## 2. Solution Approach with Usecase
**User Workflow:**
1. Supply a JSON portfolio containing a par yield curve, bond term sheets, and optional primary-issuance investor limit bids (`data/sample_portfolio.json`).
2. `YieldCurve.bootstrap_from_par_curve` constructs discount factors; `generate_cash_flows` builds unadjusted accrual and business-day-adjusted payment schedules.
3. `price_bond` computes clean/dirty prices, accrued interest (including negative ex-dividend accrued), YTM, durations, convexity, DV01, and Z-spread.
4. `clear_primary_issuance` and `supply_shock_analysis` clear uniform-price auctions with pro-rata tie-breaking and compute point/arc price elasticity of demand ($\varepsilon_d$).
5. `batch.py` packs schedules into Structure-of-Arrays (SoA) buffers for deterministic multi-core Numba JIT valuation.

**Key Trade-Off:** Pure-Python + Numba JIT runtime (zero runtime `QuantLib` dependency) keeps the engine lean and modifiable live, while `QuantLib` serves solely as an external differential test oracle.

## 3. User Interface Design
The `bond-engine` CLI exposes `run`, `price --input <file>`, `bench --n-bonds N`, and `serve` (launching an offline-capable Web UI workbench at `localhost:8000` with live bond repricing, bootstrapped curve/demand SVG charts, supply-shock slider, and `--json-out` artifacts).

## 4. System Architecture & Technical Approach
- **Calendars & Day Counts (`calendars.py`, `daycount.py`):** O(1) `frozenset` calendars (`USNY`, `TARGET`, `IN_MUMBAI`) and exact ISDA/ICMA conventions (`ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA` stub stepping, `30/360 US`, `30E/360`, `30E/360 ISDA`).
- **Schedule & Pricing (`schedule.py`, `pricing.py`):** Separates unadjusted accrual periods from adjusted payment dates across bullet, zero-coupon, amortizing, step-up, floating (floor/cap), 4 stub modes, and ex-dividend cutoffs. Present values use Neumaier summation; YTM uses analytical-derivative Newton-Raphson with bracketed Brent fallback across $y \in (-f, 100]$.
- **Demand Elasticity (`elasticity.py`):** `IsoElasticDemand`, `LinearDemand`, `SemiLogDemand`, and empirical `OrderBookDemand` (smoothed $\varepsilon_d$ and uniform-price pro-rata clearing).
- **Batch Engine (`batch.py`):** Packs schedules into contiguous `(N, max_cf)` `float64` SoA buffers for `@njit(parallel=True)` LLVM kernels.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** Clean/dirty parity (`< 1e-11`), price↔YTM round-trip (`< 1e-10`), strict monotonicity ($dP/dy < 0$) and positive convexity, par-bond identity, day-count additivity, non-positive demand elasticity ($\varepsilon_d \le 0$) with allocation conservation ($\le \text{Supply}$), and bit-exact serial-vs-parallel batch equality (`0.0` diff via strictly sequential per-bond cash-flow loops inside `prange`).
- **Edge & Oracle Coverage:** 59 `pytest` + `Hypothesis` + `QuantLib 1.41` tests covering `-4%` to `+80%` yields, 1-day maturity, leap-year boundaries, short/long stubs, weekend payment lags, and Web UI endpoints.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python `3.11.9`, Windows (`13th Gen Intel Core i7-13620H`, 16 logical CPUs), `numpy 2.1.3`, `numba 0.61.2`, 20,000 synthetic bonds (max 68 cash flows/bond), `uv.lock` pinned.

| Execution Mode | Throughput | Batch Time (20k) | Speedup |
| :--- | ---: | ---: | ---: |
| Pure Python Baseline | 133,308 bonds/s | 150.03 ms | 1.0x |
| Numba JIT Serial | 1,232,574 bonds/s | 16.23 ms | 9.2x |
| Numba JIT Parallel | 10,654,733 bonds/s | 1.88 ms | 79.9x |
| Numba YTM Solve Parallel | 2,840,223 solves/s | 7.04 ms | — |

- **Single-Call Latency (JIT, 500 samples):** `p50 = 6.00 µs`, `p95 = 7.30 µs`, `p99 = 10.20 µs`.
- **Determinism & Accuracy:** `|Serial - Parallel| = 0.0e+00` (price & YTM); 20k-bond YTM round-trip max error `1.60e-14`.

## 7. Trade-Off Analysis & Scalability Limits
- **Padding vs. Indirection:** Fixed `(N, max_cf)` dense padding maximizes SIMD vectorization and simplifies kernels, trading memory when portfolios mix 1Y and 50Y bonds.
- **10x Scale Bottlenecks & Remediation:** At 200k+ bonds or streaming repricing, Python-side `pack_bond_batch` schedule generation becomes the dominant bottleneck, and dense `max_cf` padding wastes cache bandwidth. Remediation: move schedule/DCF generation into Numba/Rust structs using CSR (`indptr`, `amounts`, `times`) jagged arrays and pre-cache static cash-flow packs across market-tick updates.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity coding assistant for scaffolding, Numba kernel generation, and test authoring.
- **Flawed Logic Caught & Fixed:** In initial `pricing.py`, `_effective_future_flows` matched the active accrual period via `accrual_start <= settlement_date < accrual_end`. When a coupon date fell on a non-business day (`2025-02-15` Sat rolled under `USNY Following` to `2025-02-18`), settling on `2025-02-16` fell between `accrual_end` and `payment_date`: the engine accrued `0.0166` from the *next* period while still discounting the unpaid `$3.00` coupon, causing a `$2.98` Clean Price error (`104.1355` vs `QuantLib` `101.1521`). **Fix:** select the first coupon with `payment_date > settlement_date` and clamp accrued calculation to `min(settlement_date, accrual_end)`, restoring `1e-8` QuantLib parity.
