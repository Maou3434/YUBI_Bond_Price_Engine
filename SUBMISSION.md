**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Abimanyu Jayaganesh  
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT) | 23BCE2070  
**GitHub Repository Link:** https://github.com/Maou3434/YUBI_Bond_Price_Engine  
**Target Commit Hash:** 113ea960b9de008b4eaa33a64d637cffca2192e0

## 1. Problem Definition
Fixed-income platforms require deterministic, sub-millisecond bond valuation across heterogeneous term sheets, market conventions, yield curves, and investor demand schedules. Naive floating-point pricing engines fail silently on day-count boundary rules (`ACT/ACT ICMA` irregular stubs, `30/360 US` February EOM), weekend payment lags, non-convergent YTM solves under negative/distressed yields, non-deterministic parallel reductions, or omit primary-issuance demand elasticity.

## 2. Solution Approach with Usecase
**Workflow:**
1. Load JSON par curve, bond term sheets, and primary-issuance investor bids (`data/sample_portfolio.json`).
2. `YieldCurve.bootstrap_from_par_curve` builds log-linear discount factors; `generate_cash_flows` constructs accrual and payment schedules.
3. `price_bond` outputs clean/dirty prices, accrued interest, YTM, durations, convexity, DV01, and Z-spread.
4. `clear_primary_issuance` and `supply_shock_analysis` clear auctions with pro-rata tie-breaking and demand elasticity ($\varepsilon_d$).
5. `batch.py` packs schedules into Structure-of-Arrays (SoA) buffers for deterministic Numba JIT valuation.

**Trade-Off:** Pure-Python + Numba runtime (no runtime `QuantLib`) keeps the engine lean for live adaptation, reserving `QuantLib` as test oracle.

## 3. User Interface Design
The `bond-engine` CLI exposes `run`, `price --input <file>`, `bench --n-bonds N`, and `serve` (launching an offline-capable Web UI workbench at `localhost:8000` with live bond repricing, bootstrapped curve/demand SVG charts, supply-shock slider, and `--json-out` artifacts).

## 4. System Architecture & Technical Approach
- **Calendars & Day Counts (`calendars.py`, `daycount.py`):** O(1) `frozenset` calendars (`USNY`, `TARGET`, `IN_MUMBAI`) and exact ISDA/ICMA conventions (`ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA` stub stepping, `30/360 US`, `30E/360`, `30E/360 ISDA`).
- **Schedule & Pricing (`schedule.py`, `pricing.py`):** Separates accrual periods from payment dates across bullet, zero, amortizing, step-up, floating, 4 stubs, and ex-div cutoffs. Present values use Neumaier summation; YTM uses Newton-Raphson + bracketed Brent fallback across $y \in (-f, 10^8]$.
- **Demand Elasticity (`elasticity.py`):** `IsoElasticDemand`, `LinearDemand`, `SemiLogDemand`, and empirical `OrderBookDemand` (smoothed $\varepsilon_d$ and uniform-price pro-rata clearing).
- **Batch Engine (`batch.py`):** Packs schedules into contiguous `(N, max_cf)` `float64` SoA buffers for `@njit(parallel=True)` LLVM kernels.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** Clean/dirty parity (`< 1e-11`), price↔YTM round-trip (`< 1e-10`), strict monotonicity ($dP/dy < 0$) and positive convexity, par-bond identity, day-count additivity, non-positive demand elasticity ($\varepsilon_d \le 0$) with allocation conservation ($\le \text{Supply}$), and bit-exact serial-vs-parallel batch equality (`0.0` diff via strictly sequential per-bond cash-flow loops inside `prange`).
- **Edge & Oracle Coverage:** 68 `pytest` + `Hypothesis` + `QuantLib 1.41` tests covering all 7 day counts, 4 stubs, amortizing/step-up/floating/ex-div bonds, `PiecewiseLogLinearDiscount` curve oracle (`1`, `2`, `4` freq), `-80%..+80%` yields, near-zero prices, 1-day maturity, invalid target rejection, and Web UI.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python `3.11.9`, Windows (`13th Gen Intel Core i7-13620H`, 16 logical CPUs), `numpy 2.1.3`, `numba 0.61.2` (`threads=16`, `layer=omp`), 20,000 synthetic bonds (`seed=42`, max 68 CFs/bond), median of 5 warm trials (`uv.lock` pinned).

| Mode (20k Bonds) | Throughput | Runtime | Speedup |
| :--- | ---: | ---: | ---: |
| End-to-End (Schedule+Pack+Par) | 3,020 bonds/s | 6,623.02 ms | — |
| Python 6-Metric (Pre-Packed) | 27,377 bonds/s | 730.54 ms | 1.0x |
| Numba JIT Serial (Pre-Packed) | 755,070 bonds/s | 26.49 ms | 27.6x |
| Numba JIT Parallel (Pre-Packed) | 1,327,202 bonds/s | 15.07 ms | 48.5x |
| Numba YTM Solve Parallel | 568,852 solves/s | 35.16 ms | — |

- **Single-Call Latency (500 samples):** `p50 = 13.90 µs`, `p95 = 22.10 µs`, `p99 = 50.42 µs`.
- **Parity & Accuracy:** `|Serial - Parallel| = 0.0e+00`, `|Python6 - JIT| = 0.00e+00` across all 6 outputs; 20k-bond YTM round-trip max error `1.60e-14`.

## 7. Trade-Off Analysis & Scalability Limits
- **Padding vs. Indirection:** Fixed `(N, max_cf)` dense padding maximizes SIMD vectorization and simplifies kernels, trading memory when portfolios mix 1Y and 50Y bonds.
- **10x Scale Bottlenecks & Remediation:** `pack_bond_batch` Python schedule generation accounts for `99.8%` of cold end-to-end time (`6,608.0 ms` vs `15.1 ms` kernel), and dense `max_cf` padding wastes cache bandwidth. Remediation: compile schedule generation into Numba/Rust CSR (`indptr`, `amounts`, `times`) jagged arrays and pre-cache static packs across market ticks.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity coding assistant for scaffolding, Numba kernel generation, and test authoring.
- **Flawed Logic Caught & Fixed:** In initial `pricing.py`, `_effective_future_flows` matched the active accrual period via `accrual_start <= settlement_date < accrual_end`. When a coupon date fell on a non-business day (`2025-02-15` Sat rolled under `USNY Following` to `2025-02-18`), settling on `2025-02-16` fell between `accrual_end` and `payment_date`: the engine accrued `0.0166` from the *next* period while still discounting the unpaid `$3.00` coupon, causing a `$2.98` Clean Price error (`104.1355` vs `QuantLib` `101.1521`). **Fix:** select the first coupon with `payment_date > settlement_date` and clamp accrued calculation to `min(settlement_date, accrual_end)`, restoring `1e-8` QuantLib parity.
