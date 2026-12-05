# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income valuation, yield-curve bootstrapping, risk analytics, and primary-issuance demand elasticity engine in Python + Numba.

---

## One-Command Execution Routine (< 3 Minutes)

Run the complete test suite (**68** unit, property-based, invariant, curve, batch-parity, web UI, and QuantLib differential oracle tests), portfolio valuation, demand-elasticity clearing analysis, and 20,000-bond median-of-5 batch benchmark inside a digest-pinned container:

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

Or locally with `uv` (`0.11.22`, pinned via `uv.lock`):

```bash
uv sync --frozen && uv run --frozen pytest -v --hypothesis-seed=20250616 && uv run --frozen bond-engine run
```

Or via `make`:

```bash
make docker-run   # containerized build + end-to-end CLI run
make docker-ui    # launch interactive Web UI workbench at http://localhost:8000
make run          # local uv run
```

### Interactive Web UI Workbench

Launch the zero-dependency interactive fixed-income workbench inside Docker and open **http://localhost:8000**:

```bash
docker run --rm -p 8000:8000 yubi-bond-engine uv run --frozen bond-engine serve --host 0.0.0.0 --port 8000
```

---

## Reproducibility, Pinned Stack & CI

- **Container Base:** `python:3.11.9-slim@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317` (official multi-arch manifest list for `linux/amd64` and `linux/arm64`)
- **Build Tooling:** `uv==0.11.22`, `hatchling==1.33.0`, `packaging==26.4`, `pathspec==1.1.1`, `pluggy==1.7.0`, `tomlkit==0.15.3`, `trove-classifiers==2026.9.21.13`
- **Runtime Dependencies:** `numpy==2.1.3`, `numba==0.61.2` (zero runtime `QuantLib` dependency)
- **Dev / Oracle Dependencies:** `pytest==8.4.2`, `hypothesis==6.170.27`, `QuantLib==1.41`
- **Automated CI:** [.github/workflows/ci.yml](.github/workflows/ci.yml) runs the full 68-test suite (`--hypothesis-seed=20250616`), `SUBMISSION.md` word-count gate, CLI smoke run, and Docker build/run on every push or PR to `main`.

---

## Measured Benchmarks (Median of 5 Warm Trials)

**Environment:** Python `3.11.9`, Windows (`13th Gen Intel Core i7-13620H`, 16 logical CPUs), `numpy==2.1.3`, `numba==0.61.2` (`threads=16`, `layer=omp`), `20,000` synthetic bonds (`seed=42`, max `68` cash flows/bond):

| Mode | Throughput | Runtime | Speedup |
| :--- | ---: | ---: | ---: |
| End-to-End (Schedule Gen + Pack + Parallel) | 3,020 bonds/s | 6,623.02 ms | — |
| Python 6-Metric Baseline (Pre-Packed) | 27,377 bonds/s | 730.54 ms | 1.0x |
| Numba JIT Serial (Pre-Packed) | 755,070 bonds/s | 26.49 ms | 27.6x |
| Numba JIT Parallel (Pre-Packed) | 1,327,202 bonds/s | 15.07 ms | 48.5x |
| Numba YTM Solve Parallel (Pre-Packed) | 568,852 solves/s | 35.16 ms | — |

- **Single-Call Latency (500 samples):** `p50 = 13.90 µs`, `p95 = 22.10 µs`, `p99 = 50.42 µs`
- **Parity & Accuracy:** `|Serial - Parallel| = 0.0e+00`, `|Python6 - JIT| = 0.00e+00`, 20k-bond YTM round-trip max error `1.60e-14`

---

## Curve Bootstrapping & Oracle Scope Notes

- **Aligned & Gapped Integer-Period Curves:** Annual (`1`), Semiannual (`2`), and Quarterly (`4`) par curves under `30/360 BondBasis` + `NullCalendar` are cross-validated directly against independently constructed `QuantLib` `DepositRateHelper` + `FixedRateBondHelper` instruments via `QuantLib.PiecewiseLogLinearDiscount` (`1e-11` DF/zero parity).
- **Fractional Non-Aligned Tenors:** Tenors not aligned to `1/frequency` (e.g., `0.75Y`, `1.25Y`, `2.5Y`) follow backward first-stub coupon spacing and are verified via exact par-repricing self-consistency (`|PV - 1.0| < 1e-12`) rather than external `QuantLib` bond helpers.

---

## Architecture & Module Map

```text
YUBI_Bond_Price_Engine/
├── .github/workflows/ci.yml  # Automated pytest, QuantLib, Hypothesis & Docker CI
├── AGENT.md                  # Engineering constitution & verification guardrails
├── README.md                 # Architecture, pins, benchmarks & execution guide
├── SUBMISSION.md             # Technical write-up (<= 800 words, Yubi 8-section spec)
├── Dockerfile                # Digest-pinned Python 3.11.9-slim + uv==0.11.22
├── Makefile                  # Convenience run/test/bench/docker targets
├── pyproject.toml            # Exact-pinned build, runtime & dev/oracle dependencies
├── uv.lock                   # Deterministic dependency lockfile
├── data/
│   └── sample_portfolio.json # Par curve, 10 multi-convention bonds & auction book
├── src/bond_engine/
│   ├── types.py              # Immutable domain enums, BondSpec, CashFlow, Result types
│   ├── calendars.py          # O(1) USNY / TARGET / IN_MUMBAI calendars & roll rules
│   ├── daycount.py           # ACT/360, ACT/365F, ACT/ACT ISDA & ICMA, 30/360 US, 30E/360, 30E/360 ISDA
│   ├── schedule.py           # Regular, 4 stub types, amortizing, step-up & floating schedules
│   ├── curve.py              # Par-curve bootstrapper & log-linear DF interpolation
│   ├── pricing.py            # Neumaier sum, accrued/ex-div, hybrid NR+Brent YTM, Z-spread, duration/DV01
│   ├── elasticity.py         # Demand curves, point/arc elasticity & uniform-price book clearing
│   ├── batch.py              # Contiguous SoA Numba serial/parallel kernels & benchmark harness
│   ├── web.py                # Zero-dependency stdlib HTTP server & interactive terminal UI
│   └── cli.py                # CLI (`run`, `price`, `bench`, `serve`)
└── tests/
    ├── test_daycount.py          # ISDA/ICMA conventions & Feb/leap-year rules
    ├── test_schedule.py          # Stubs, payment lag, amortizing, step-up, floating, ex-div
    ├── test_curve.py             # Curve validation, gap bootstrap & QuantLib PiecewiseLogLinear oracle
    ├── test_pricing_and_risk.py  # Par identity, -4%..+80% YTM, Z-spread, effective duration
    ├── test_elasticity.py        # Parametric curves, pro-rata clearing, supply shocks
    ├── test_invariants.py        # Hypothesis property tests (all 7 day counts, all structures)
    ├── test_batch_parity.py      # 6-metric Python/JIT parity & extreme YTM stress tests
    ├── test_oracle_quantlib.py   # Differential bond oracle verification against QuantLib 1.41
    └── test_web.py               # In-process HTTP integration tests for the Web UI workbench
```

---

## CLI Usage

```bash
# End-to-end sample portfolio, primary-issuance clearing & 20k-bond benchmark
uv run bond-engine run

# Price an unseen JSON portfolio
uv run bond-engine price --input path/to/portfolio.json --json-out out.json

# Run standalone batch benchmark (JSON output)
uv run bond-engine bench --n-bonds 50000
```
