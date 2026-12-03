# AGENT.md — Project Constitution & Engineering Guidelines

**Target Challenge:** Yubi Engineering Campus Challenge — **Problem 1: High-Precision Bond Pricing Engine**
**Hard Cutoff:** **Sunday, 5:00 PM IST** (freeze exact Git commit SHA on or before cutoff; zero post-deadline commits on the submitted branch).

This document is the binding engineering specification for every coding agent and contributor working in this repository. Every architectural choice, code change, test, benchmark, and document must satisfy Yubi's non-negotiable mandates and scoring pillars.

---

## 1. Mission & Scoring Rubric Alignment

**Problem 1 Scope:** Construct a deterministic, high-throughput bond pricing engine that handles market data, complex term-sheet conventions, day-count fractions, cash-flow schedules, and price elasticity of demand.

All engineering effort must optimize the four Yubi evaluation pillars:
1. **Correctness & System Invariants (35%):** Stability under stress tests, unseen term sheets, and adversarial edge cases with zero invariant or financial-convention violations.
2. **Software Engineering Rigor & Maintainability (25%):** Clean modularization, strict dependency pinning, full container reproducibility, concise documentation, and comprehensive automated tests.
3. **Performance Optimization & Quantitative Depth (20%):** Statistically validated latency percentiles, throughput speedups, scaling behavior, and numerical validation under dynamic workloads.
4. **Technical Defense & Architectural Mastery (20%):** Transparent, readable architecture that the candidate can explain line-by-line and modify live under changed constraints during the defense session.

---

## 2. Non-Negotiable Mandates & Repository Schema

### Required Directory Layout
Conform strictly to Yubi's expected repository schema (naming the root repo `yubi-challenge-<identifier>` when pushed):

```text
yubi-challenge-/
├── AGENT.md          # Project constitution & AI guardrails (this file)
├── README.md         # Architectural execution flow & single-command run routine
├── SUBMISSION.md     # Technical report (STRICTLY <= 800 words, exact 8-section schema)
├── Dockerfile        # Reproducible container + pinned lockfile (Cargo.lock / pyproject.toml / uv.lock)
├── src/              # Modular, lean, enterprise-grade codebase
└── tests/            # Unit, edge-case, differential oracle, property-based, and invariant suites
```

### Hard Technical Mandates
1. **One-Command Execution Routine:** `README.md` must expose a single command (e.g., `make run` or `docker run ...`) that builds and runs the full solution end-to-end on sample evaluation data in **strictly under 3 minutes**.
2. **Strict Dependency Pinning:** Pin 100% of dependencies via lockfiles (`Cargo.lock`, `uv.lock`, `poetry.lock`, or pinned `requirements.txt` / `pyproject.toml`). Docker builds must be deterministic and offline-reproducible at runtime—zero external API keys, live web calls, or unpinned packages.
3. **Empirical Proof via Invariant Verification:** Automated tests in `tests/` must explicitly prove core mathematical and systems invariants rather than checking only happy-path examples.
4. **Dynamic & Adversarial Generalization:** Zero hardcoded logic, lookup tables, or test-fitted shortcuts. All logic must generalize to unseen term sheets, stress workloads, and adversarial inputs.
5. **Codebase Freeze Post-5:00 PM IST:** Never push commits to the submitted branch after Sunday 5:00 PM IST. Evaluation checks out the exact submitted Git commit SHA.

---

## 3. Domain & Mathematical Specification (Problem 1)

### 3.1 Day-Count Conventions
Implement exact, spec-compliant day-count fraction (`DCF(d1, d2, ref_start, ref_end)`) rules for:
- `ACT/360`
- `ACT/365F` (Actual/365 Fixed)
- `ACT/ACT ISDA` (splitting intervals across leap and non-leap calendar years using `/366` and `/365`)
- `ACT/ACT ICMA` (using reference notional period length and payment frequency, handling irregular short/long stubs cleanly)
- `30/360 US` (Bond Basis, including full End-of-Month February 28/29 rules and 31st-day clamping)
- `30E/360` (Eurobond basis)
- `30E/360 ISDA` (including maturity-date Feb exception)

### 3.2 Business-Day & Cash-Flow Schedule Conventions
- **Business-Day Roll Rules:** `Unadjusted`, `Following`, `Modified Following`, `Preceding`, `Modified Preceding`, and `End-of-Month (EOM)` preservation.
- **Holiday Calendars:** Pluggable calendar interface (e.g., `TARGET`, `USNY`, `IN_MUMBAI` / custom weekend+holiday sets) with O(1) or O(log N) business-day checks.
- **Instrument & Schedule Structures:**
  - Zero-coupon, fixed-rate bullet, amortizing / sinking-fund, step-up coupon, and floating-rate (index + spread + floor/cap) bonds.
  - Regular schedules plus irregular front/back stubs (short and long stubs).
  - Explicit separation between **unadjusted accrual periods** and **business-day-adjusted payment dates**, plus **ex-dividend** cutoff support.

### 3.3 Pricing, Yield & Risk Analytics
- **Accrued Interest, Clean Price, Dirty Price:** Exact accrued interest calculation from last coupon date to settlement date; strict clean/dirty conversion.
- **Yield-to-Maturity (YTM) Solver:** Hybrid root finder combining fast **Newton-Raphson** (using analytical derivative wrt yield) with a **bracketed Brent's method fallback** so convergence is mathematically guaranteed across negative yields, zero yields, near-maturity, and deep-discount/distressed bonds.
- **Risk & Curve Metrics:**
  - Macaulay Duration, Modified Duration, Effective Duration (bump-and-reprice), Convexity, DV01 / PV01.
  - Spot/zero-curve discounting and **Z-spread** solver over bootstrapped or interpolated yield curves.

### 3.4 Price Elasticity of Demand (First-Class Requirement)
Do **not** treat "price elasticity of demand" as an afterthought. Implement a dedicated, clean module covering both:
1. **Fixed-Income Price/Yield Sensitivity:** Percentage price change per unit yield/rate shift and duration-convexity approximation vs. exact repricing.
2. **Market / Primary-Issuance Demand Curve Elasticity:**
   - Investor demand curve modeling (downward-sloping quantity demanded $Q(P)$ or $Q(y)$, supporting piecewise/book-building order books and parametric curves).
   - Point elasticity $\varepsilon_d = \frac{dQ / Q}{dP / P}$ and midpoint arc elasticity.
   - Primary issuance book-building clearing engine: given an issue supply $S$ and investor bids, compute market-clearing price/yield, marginal bid allocation, bid-to-cover ratio, and clearing price/yield sensitivity under supply or rate shocks.

### 3.5 Numerical Precision & Determinism Policy
- Define and document the precision representation explicitly (e.g., `f64` with Kahan/Neumaier compensated summation where needed, or fixed-point/decimal for exact currency rounding—never mix ad-hoc rounding modes).
- Guarantee **bit-exact determinism** across repeated runs and across single-threaded vs. multi-threaded batch execution:
  - Fixed reduction order (no unordered parallel float reduction).
  - Zero dependency on wall-clock time, random seeds without explicit seed injection, locale settings, or hash-map iteration order.

---

## 4. Mandatory System Invariants (35% Rubric Pillar)

The automated test suite in `tests/` must explicitly assert and stress-test all of the following invariants:

1. **Clean/Dirty Parity:**
   $$\text{Dirty Price} = \text{Clean Price} + \text{Accrued Interest}$$
   to within defined numerical tolerance across all conventions and ex-dividend regimes.
2. **Price–Yield Round-Trip Accuracy:**
   $$|\text{Price}(\text{YTM}(P)) - P| < 10^{-10}$$
   across par, discount, premium, negative-yield, short-stub, and near-maturity bonds.
3. **Monotonicity & Convexity (Option-Free Positive-Cash-Flow Bonds):**
   - Strictly decreasing price with yield: $y_1 < y_2 \implies P(y_1) > P(y_2)$.
   - Strictly positive convexity: $d^2P/dy^2 > 0$.
4. **Par Bond Identity:**
   - When coupon rate equals YTM on a regular coupon date with regular compounding and no stubs, Clean Price equals Par (e.g., `100.0`) and Accrued Interest equals `0.0`.
5. **Day-Count Boundary Invariants:**
   - Non-negativity for $d_1 \le d_2$; zero when $d_1 = d_2$.
   - Additivity across contiguous split intervals for `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA`.
   - Exact leap-year boundary behavior (`2024-02-29`) and `30/360 US` vs `30E/360` end-of-February handling.
6. **Demand Elasticity & Clearing Invariants:**
   - Downward-sloping demand curves strictly satisfy $\varepsilon_d \le 0$.
   - Allocation conservation: $0 \le \sum \text{allocated}_i \le \text{Supply}$.
   - Increasing issuance supply $S$ monotonically lowers or preserves clearing price (raises or preserves clearing yield).
7. **Execution Determinism:**
   - Serial batch pricing and multi-threaded batch pricing produce identical outputs bit-for-bit.

---

## 5. Vibe-Coding Guardrails & Anti-Hallucination Protocol

Because AI-assisted development can introduce subtle, silent domain bugs or unnecessary code bloat, strictly enforce these guardrails:

### 5.1 Independent Oracle Verification (Never Trust Self-Written Happy-Path Tests)
- Cross-validate day-count fractions, schedules, accrued interest, prices, yields, duration, and convexity against an **independent reference oracle** (e.g., `QuantLib` test vectors and/or published ISDA/ICMA examples).
- Combine differential oracle tests with **randomized property-based fuzz testing** (e.g., `Hypothesis` in Python or `proptest` in Rust) covering extreme dates, leap years, 1-day-to-maturity, 50-year tenors, 0% coupons, high coupons, and negative yields.

### 5.2 Known LLM Fixed-Income Pitfalls Checklist
Before marking any module complete, explicitly audit for these 7 common AI mistakes:
1. Confusing `30/360 US` end-of-February EOM rules with `30E/360`.
2. Failing to split `ACT/ACT ISDA` across December 31 / January 1 when spanning leap and non-leap years.
3. Computing `ACT/ACT ICMA` irregular stubs without the notional reference period.
4. Mixing up **unadjusted accrual period dates** with **business-day-adjusted payment dates** when computing accrued interest vs. discounting.
5. Using unguarded Newton-Raphson for YTM that diverges or divides by zero on near-maturity, zero-coupon, or distressed/negative-yield inputs.
6. Introducing non-deterministic floating-point drift during parallel batch reductions.
7. Ignoring or stubbing out **"price elasticity of demand"** instead of modeling it rigorously.

### 5.3 Anti-Bloat & Live-Defense Readiness Rule
- **Keep the codebase lean, modular, and readable.** Avoid over-engineered abstractions, dead code, or sprawling wrappers.
- Every module must own a single clear responsibility (e.g., `calendars`, `daycount`, `schedule`, `pricing`, `risk`, `elasticity`, `market_data`).
- Write concise docstrings explaining **why** key design choices and conventions work the way they do—not redundant narration of what syntax does.
- Design clean interfaces/traits so live modifications during the 20% Technical Defense (e.g., adding a new day-count convention, callable schedule, or tax rule) require editing one isolated module without cascading rewrites.

### 5.4 Mandatory AI Bug Audit Log (For `SUBMISSION.md` Section 8)
- Maintain a running engineering note (e.g., in an internal `AI_AUDIT_LOG.md` kept out of or cleaned before final freeze if needed, or tracked in commit/PR notes) of **real** bugs, wrong assumptions, or oracle mismatches produced by AI tools during build/testing.
- Capture the exact symptom, root-cause diagnosis, and fix. At least one genuine, technically specific instance **must** appear in Section 8 of `SUBMISSION.md`.

---

## 6. Performance & Benchmarking Standards (20% Rubric Pillar)

- Build a repeatable benchmark harness (`make bench` or part of the main run) measuring:
  - **Throughput:** bonds priced per second (single-core and multi-core) and YTM solves per second.
  - **Latency Percentiles:** p50, p95, and p99 per-bond latency (in microseconds).
  - **Baseline vs. Optimized Speedup:** Compare a clean naive baseline against the optimized engine (e.g., date representation optimization, precomputed schedule/DCF structures, allocation reduction, batch/parallel scheduling).
- Always report **exact environment specs** (CPU model, core count, OS/Docker base, dataset size/profile) alongside metrics.
- Identify exact **10x throughput/data-scale bottlenecks** (e.g., memory bandwidth, date calendar lookups, solver iterations, lock contention) and document the concrete remediation architecture in `SUBMISSION.md` Section 7.

---

## 7. `SUBMISSION.md` Compliance Gate & Pre-Freeze Checklist

### `SUBMISSION.md` Strict Requirements
- **Word Limit:** **STRICTLY <= 800 words total.** Verify word count programmatically before finalizing.
- **Required Header:**
  - `Submission Header: Problem 1 – High-Precision Bond Pricing Engine`
  - `Candidate Name: <Full Name>`
  - `Institution & Roll Identifier: <College Name | Roll Number>`
  - `GitHub Repository Link: <URL>`
  - `Target Commit Hash: <Exact 7-to-40 character SHA>`
- **Required 8 Sections (exact order):**
  1. `Problem Definition`
  2. `Solution Approach with usecase` (step-by-step user flow + decision trade-offs & rationale)
  3. `User Interface Design wherever applicable` (CLI / API / structured output schema)
  4. `System Architecture & Technical Approach` (math/domain formulation + data structures/algorithms)
  5. `Invariants, Concurrency & Edge Conditions`
  6. `Empirical Benchmarks & Performance Metrics` (with environment parameters & baseline assumptions)
  7. `Trade-Off Analysis & Scalability Limits` (including 10x bottleneck analysis & remediation)
  8. `AI Assistance Audit Log (Mandatory)` (LLM tools used + at least one real AI flaw, technical diagnosis, and fix)

### Pre-Freeze Verification Checklist (Run Before Sunday 5:00 PM IST)
- [ ] Repo matches required schema (`README.md`, `SUBMISSION.md`, `Dockerfile` + lockfile, `src/`, `tests/`).
- [ ] Clean `docker build` succeeds from scratch with pinned dependencies and zero manual steps.
- [ ] Single execution command in `README.md` completes end-to-end sample evaluation in **< 3 minutes**.
- [ ] All unit, edge-case, independent-oracle, property-based, and invariant tests pass (`exit code 0`).
- [ ] Determinism check passes across repeated serial and parallel runs.
- [ ] Zero hardcoded answers, magic lookup tables, or post-cutoff commits.
- [ ] `SUBMISSION.md` contains all required headers/sections and is **<= 800 words**.
- [ ] Target commit SHA recorded and submitted before **Sunday, 5:00 PM IST**.
