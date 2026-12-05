# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income valuation, yield-curve bootstrapping, risk analytics, and primary-issuance demand elasticity engine in Python + Numba.

---

## One-Command Execution Routine (< 3 Minutes)

Run the complete test suite (66 unit, property-based, invariant, curve, batch-parity, web UI, and QuantLib oracle tests), portfolio valuation, demand-elasticity clearing analysis, and 20,000-bond batch benchmark inside a pinned, reproducible container:

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

Or locally with `uv` (pinned via `uv.lock`):

```bash
uv sync --frozen && uv run --frozen pytest -q && uv run --frozen bond-engine run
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

## Architecture & Module Map

```text
yubi-challenge-bond-engine/
├── AGENT.md                  # Engineering constitution & verification guardrails
├── README.md                 # Architecture & one-command execution guide
├── SUBMISSION.md             # Technical write-up (<= 800 words, Yubi 8-section spec)
├── Dockerfile                # Reproducible Python 3.11-slim + pinned uv==0.11.22
├── Makefile                  # Convenience run/test/bench/docker targets
├── pyproject.toml            # Package definition & entry point (`bond-engine`)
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
│   ├── web.py                # Zero-dependency stdlib HTTP server & interactive SVG workbench UI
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

# Run standalone batch benchmark
uv run bond-engine bench --n-bonds 50000
```
