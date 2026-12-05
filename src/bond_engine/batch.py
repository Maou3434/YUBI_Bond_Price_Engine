"""High-throughput Structure-of-Arrays (SoA) batch pricing & YTM engine via Numba JIT."""

from __future__ import annotations

import math
import os
import platform
import time
from dataclasses import dataclass
from datetime import date, timedelta

import numba
import numpy as np
from numba import get_num_threads, njit, prange, threading_layer

from bond_engine.pricing import _discount_periods, _effective_future_flows
from bond_engine.schedule import generate_cash_flows
from bond_engine.types import (
    BondSpec,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


@dataclass(frozen=True, slots=True)
class BatchPack:
    """Contiguous Structure-of-Arrays representation of N heterogeneous bond schedules."""

    cf_amounts: np.ndarray  # shape (N, max_cf), float64
    cf_times: np.ndarray    # shape (N, max_cf), float64
    cf_counts: np.ndarray   # shape (N,), int32
    accrued: np.ndarray     # shape (N,), float64
    freqs: np.ndarray       # shape (N,), float64
    coupon_rates: np.ndarray  # shape (N,), float64


@dataclass(frozen=True, slots=True)
class BatchOutput:
    """Vectorized valuation and risk metrics returned by batch kernels."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


def pack_bond_batch(
    specs: list[BondSpec],
    settlement_dates: list[date],
) -> BatchPack:
    """Flatten heterogeneous bond cash-flow schedules into cache-contiguous 2D arrays."""
    if len(specs) != len(settlement_dates):
        raise ValueError("specs and settlement_dates must have equal length.")
    n = len(specs)
    if n == 0:
        raise ValueError("Batch cannot be empty.")

    staged: list[tuple[list[float], list[float], float, float, float]] = []
    max_cf = 1
    for spec, settle in zip(specs, settlement_dates):
        cfs = generate_cash_flows(spec)
        future, acc, _ = _effective_future_flows(spec, settle, cfs)
        times = _discount_periods(spec, settle, future)
        amounts = [cf.total_amount for cf in future]
        freq = float(int(spec.frequency) if spec.frequency != Frequency.ZERO else 2)
        staged.append((amounts, times, acc, freq, spec.coupon_rate))
        if len(amounts) > max_cf:
            max_cf = len(amounts)

    cf_amounts = np.zeros((n, max_cf), dtype=np.float64)
    cf_times = np.zeros((n, max_cf), dtype=np.float64)
    cf_counts = np.zeros(n, dtype=np.int32)
    accrued = np.zeros(n, dtype=np.float64)
    freqs = np.zeros(n, dtype=np.float64)
    coupon_rates = np.zeros(n, dtype=np.float64)

    for i, (amts, tms, acc, freq, cpn) in enumerate(staged):
        cnt = len(amts)
        cf_counts[i] = cnt
        if cnt > 0:
            cf_amounts[i, :cnt] = amts
            cf_times[i, :cnt] = tms
        accrued[i] = acc
        freqs[i] = freq
        coupon_rates[i] = cpn

    return BatchPack(
        cf_amounts=cf_amounts,
        cf_times=cf_times,
        cf_counts=cf_counts,
        accrued=accrued,
        freqs=freqs,
        coupon_rates=coupon_rates,
    )


@njit(cache=False)
def _price_one_bond(
    amounts_row: np.ndarray,
    times_row: np.ndarray,
    cnt: int,
    acc: float,
    f: float,
    y: float,
) -> tuple[float, float, float, float, float, float]:
    """Price and risk for one bond in deterministic sequential cash-flow order."""
    if cnt == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    base = 1.0 + y / f
    inv_base = 1.0 / base
    inv_base2 = inv_base * inv_base

    # Neumaier compensated accumulation for deterministic accuracy
    pv_sum = 0.0
    pv_c = 0.0
    d1_sum = 0.0
    d1_c = 0.0
    d2_sum = 0.0
    d2_c = 0.0

    for k in range(cnt):
        c = amounts_row[k]
        t = times_row[k]
        df = base ** (-f * t)
        pv = c * df

        t_pv = pv_sum + pv
        pv_c += (pv_sum - t_pv) + pv if abs(pv_sum) >= abs(pv) else (pv - t_pv) + pv_sum
        pv_sum = t_pv

        d1 = -t * pv * inv_base
        t_d1 = d1_sum + d1
        d1_c += (d1_sum - t_d1) + d1 if abs(d1_sum) >= abs(d1) else (d1 - t_d1) + d1_sum
        d1_sum = t_d1

        d2 = t * (t + 1.0 / f) * pv * inv_base2
        t_d2 = d2_sum + d2
        d2_c += (d2_sum - t_d2) + d2 if abs(d2_sum) >= abs(d2) else (d2 - t_d2) + d2_sum
        d2_sum = t_d2

    dirty = pv_sum + pv_c
    d1_tot = d1_sum + d1_c
    d2_tot = d2_sum + d2_c
    clean = dirty - acc
    mod_dur = -d1_tot / dirty if dirty > 0.0 else 0.0
    mac_dur = mod_dur * base
    conv = d2_tot / dirty if dirty > 0.0 else 0.0
    dv01 = mod_dur * dirty * 1e-4
    return dirty, clean, mac_dur, mod_dur, conv, dv01


@njit(cache=False)
def _price_batch_serial_kernel(
    cf_amounts: np.ndarray,
    cf_times: np.ndarray,
    cf_counts: np.ndarray,
    accrued: np.ndarray,
    freqs: np.ndarray,
    ytms: np.ndarray,
    out_dirty: np.ndarray,
    out_clean: np.ndarray,
    out_mac: np.ndarray,
    out_mod: np.ndarray,
    out_conv: np.ndarray,
    out_dv01: np.ndarray,
) -> None:
    n = cf_amounts.shape[0]
    for i in range(n):
        d, cl, mac, mod, conv, dv = _price_one_bond(
            cf_amounts[i],
            cf_times[i],
            cf_counts[i],
            accrued[i],
            freqs[i],
            ytms[i],
        )
        out_dirty[i] = d
        out_clean[i] = cl
        out_mac[i] = mac
        out_mod[i] = mod
        out_conv[i] = conv
        out_dv01[i] = dv


@njit(parallel=True, cache=False)
def _price_batch_parallel_kernel(
    cf_amounts: np.ndarray,
    cf_times: np.ndarray,
    cf_counts: np.ndarray,
    accrued: np.ndarray,
    freqs: np.ndarray,
    ytms: np.ndarray,
    out_dirty: np.ndarray,
    out_clean: np.ndarray,
    out_mac: np.ndarray,
    out_mod: np.ndarray,
    out_conv: np.ndarray,
    out_dv01: np.ndarray,
) -> None:
    n = cf_amounts.shape[0]
    for i in prange(n):
        d, cl, mac, mod, conv, dv = _price_one_bond(
            cf_amounts[i],
            cf_times[i],
            cf_counts[i],
            accrued[i],
            freqs[i],
            ytms[i],
        )
        out_dirty[i] = d
        out_clean[i] = cl
        out_mac[i] = mac
        out_mod[i] = mod
        out_conv[i] = conv
        out_dv01[i] = dv


@njit(cache=False)
def _pv_scalar_only(
    amounts_row: np.ndarray,
    times_row: np.ndarray,
    cnt: int,
    f: float,
    y: float,
) -> tuple[float, float]:
    base = 1.0 + y / f
    inv_base = 1.0 / base
    pv_sum = 0.0
    pv_c = 0.0
    d1_sum = 0.0
    d1_c = 0.0
    for k in range(cnt):
        c = amounts_row[k]
        t = times_row[k]
        pv = c * (base ** (-f * t))
        t_pv = pv_sum + pv
        pv_c += (pv_sum - t_pv) + pv if abs(pv_sum) >= abs(pv) else (pv - t_pv) + pv_sum
        pv_sum = t_pv

        d1 = -t * pv * inv_base
        t_d1 = d1_sum + d1
        d1_c += (d1_sum - t_d1) + d1 if abs(d1_sum) >= abs(d1) else (d1 - t_d1) + d1_sum
        d1_sum = t_d1
    return pv_sum + pv_c, d1_sum + d1_c


@njit(cache=False)
def _solve_one_ytm(
    amounts_row: np.ndarray,
    times_row: np.ndarray,
    cnt: int,
    acc: float,
    f: float,
    clean_target: float,
    init_cpn: float,
) -> float:
    if cnt == 0 or not math.isfinite(clean_target) or not math.isfinite(acc):
        return math.nan
    target_dirty = clean_target + acc
    if target_dirty <= 0.0:
        return math.nan

    y_min_hard = -f + 1e-4
    y = init_cpn
    if not math.isfinite(y) or y <= y_min_hard + 0.01:
        y = y_min_hard + 0.01
    if y > 1.0:
        y = 1.0

    tol = 1e-12
    for _ in range(25):
        pv, dp = _pv_scalar_only(amounts_row, times_row, cnt, f, y)
        diff = pv - target_dirty
        if abs(diff) <= tol:
            return y
        if abs(dp) <= 1e-14:
            break
        y_next = y - diff / dp
        if y_next <= y_min_hard or y_next > 1e6 or not math.isfinite(y_next):
            break
        if abs(y_next - y) <= tol * (1.0 + abs(y)):
            pv_next, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, y_next)
            if abs(pv_next - target_dirty) <= tol * 10.0:
                return y_next
        y = y_next

    # Bracketed bisection fallback guaranteed to converge across wide price ranges
    lo = y_min_hard + 1e-4 if y_min_hard + 1e-4 > -0.5 else -0.5
    pv_lo, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, lo)
    while pv_lo - target_dirty < 0.0:
        next_lo = 0.5 * (lo + y_min_hard)
        if abs(next_lo - lo) < 1e-12:
            break
        lo = next_lo
        pv_lo, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, lo)

    hi = 0.10
    pv_hi, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, hi)
    while pv_hi - target_dirty > 0.0 and hi < 1e8:
        hi *= 2.0
        pv_hi, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, hi)
        if not math.isfinite(pv_hi):
            break

    fa = pv_lo - target_dirty
    fb = pv_hi - target_dirty
    if not (math.isfinite(fa) and math.isfinite(fb)) or fa * fb > 0.0:
        return math.nan

    for _ in range(110):
        mid = 0.5 * (lo + hi)
        pv_mid, _ = _pv_scalar_only(amounts_row, times_row, cnt, f, mid)
        fm = pv_mid - target_dirty
        if abs(fm) <= tol or abs(hi - lo) <= tol * (1.0 + abs(mid)):
            return mid
        if fa * fm <= 0.0:
            hi = mid
        else:
            lo = mid
            fa = fm
    return 0.5 * (lo + hi)


@njit(cache=False)
def _ytm_batch_serial_kernel(
    cf_amounts: np.ndarray,
    cf_times: np.ndarray,
    cf_counts: np.ndarray,
    accrued: np.ndarray,
    freqs: np.ndarray,
    clean_prices: np.ndarray,
    coupon_rates: np.ndarray,
    out_ytms: np.ndarray,
) -> None:
    n = cf_amounts.shape[0]
    for i in range(n):
        out_ytms[i] = _solve_one_ytm(
            cf_amounts[i],
            cf_times[i],
            cf_counts[i],
            accrued[i],
            freqs[i],
            clean_prices[i],
            coupon_rates[i],
        )


@njit(parallel=True, cache=False)
def _ytm_batch_parallel_kernel(
    cf_amounts: np.ndarray,
    cf_times: np.ndarray,
    cf_counts: np.ndarray,
    accrued: np.ndarray,
    freqs: np.ndarray,
    clean_prices: np.ndarray,
    coupon_rates: np.ndarray,
    out_ytms: np.ndarray,
) -> None:
    n = cf_amounts.shape[0]
    for i in prange(n):
        out_ytms[i] = _solve_one_ytm(
            cf_amounts[i],
            cf_times[i],
            cf_counts[i],
            accrued[i],
            freqs[i],
            clean_prices[i],
            coupon_rates[i],
        )


def price_batch_jit(
    pack: BatchPack,
    ytms: np.ndarray,
    *,
    parallel: bool = True,
) -> BatchOutput:
    """Price and compute risk metrics for a packed batch using Numba JIT."""
    n = pack.cf_amounts.shape[0]
    ytms_f64 = np.ascontiguousarray(ytms, dtype=np.float64)
    out_dirty = np.empty(n, dtype=np.float64)
    out_clean = np.empty(n, dtype=np.float64)
    out_mac = np.empty(n, dtype=np.float64)
    out_mod = np.empty(n, dtype=np.float64)
    out_conv = np.empty(n, dtype=np.float64)
    out_dv01 = np.empty(n, dtype=np.float64)

    kernel = _price_batch_parallel_kernel if parallel else _price_batch_serial_kernel
    kernel(
        pack.cf_amounts,
        pack.cf_times,
        pack.cf_counts,
        pack.accrued,
        pack.freqs,
        ytms_f64,
        out_dirty,
        out_clean,
        out_mac,
        out_mod,
        out_conv,
        out_dv01,
    )
    return BatchOutput(
        dirty_prices=out_dirty,
        clean_prices=out_clean,
        macaulay_durations=out_mac,
        modified_durations=out_mod,
        convexities=out_conv,
        dv01s=out_dv01,
    )


def solve_ytm_batch_jit(
    pack: BatchPack,
    clean_prices: np.ndarray,
    *,
    parallel: bool = True,
    raise_on_invalid: bool = True,
) -> np.ndarray:
    """Solve YTM for a packed batch of clean prices via Numba JIT."""
    n = pack.cf_amounts.shape[0]
    cp_f64 = np.ascontiguousarray(clean_prices, dtype=np.float64)
    out_ytms = np.empty(n, dtype=np.float64)
    kernel = _ytm_batch_parallel_kernel if parallel else _ytm_batch_serial_kernel
    kernel(
        pack.cf_amounts,
        pack.cf_times,
        pack.cf_counts,
        pack.accrued,
        pack.freqs,
        cp_f64,
        pack.coupon_rates,
        out_ytms,
    )
    if raise_on_invalid and not np.all(np.isfinite(out_ytms)):
        bad_idx = int(np.where(~np.isfinite(out_ytms))[0][0])
        raise ValueError(
            f"Invalid or unbracketed target price at batch index {bad_idx}: "
            f"clean_price={cp_f64[bad_idx]}, accrued={pack.accrued[bad_idx]}"
        )
    return out_ytms


def _price_batch_python_baseline(pack: BatchPack, ytms: np.ndarray) -> BatchOutput:
    """Apples-to-apples pure-Python baseline computing all 6 outputs with Neumaier summation."""
    n = pack.cf_amounts.shape[0]
    out_dirty = np.empty(n, dtype=np.float64)
    out_clean = np.empty(n, dtype=np.float64)
    out_mac = np.empty(n, dtype=np.float64)
    out_mod = np.empty(n, dtype=np.float64)
    out_conv = np.empty(n, dtype=np.float64)
    out_dv01 = np.empty(n, dtype=np.float64)

    for i in range(n):
        cnt = int(pack.cf_counts[i])
        if cnt == 0:
            out_dirty[i] = 0.0
            out_clean[i] = 0.0
            out_mac[i] = 0.0
            out_mod[i] = 0.0
            out_conv[i] = 0.0
            out_dv01[i] = 0.0
            continue

        f = float(pack.freqs[i])
        acc = float(pack.accrued[i])
        base = 1.0 + float(ytms[i]) / f
        inv_base = 1.0 / base
        inv_base2 = inv_base * inv_base

        pv_sum = 0.0
        pv_c = 0.0
        d1_sum = 0.0
        d1_c = 0.0
        d2_sum = 0.0
        d2_c = 0.0

        row_a = pack.cf_amounts[i]
        row_t = pack.cf_times[i]
        for k in range(cnt):
            c = float(row_a[k])
            t = float(row_t[k])
            pv = c * (base ** (-f * t))

            t_pv = pv_sum + pv
            pv_c += (pv_sum - t_pv) + pv if abs(pv_sum) >= abs(pv) else (pv - t_pv) + pv_sum
            pv_sum = t_pv

            d1 = -t * pv * inv_base
            t_d1 = d1_sum + d1
            d1_c += (d1_sum - t_d1) + d1 if abs(d1_sum) >= abs(d1) else (d1 - t_d1) + d1_sum
            d1_sum = t_d1

            d2 = t * (t + 1.0 / f) * pv * inv_base2
            t_d2 = d2_sum + d2
            d2_c += (d2_sum - t_d2) + d2 if abs(d2_sum) >= abs(d2) else (d2 - t_d2) + d2_sum
            d2_sum = t_d2

        dirty = pv_sum + pv_c
        d1_tot = d1_sum + d1_c
        d2_tot = d2_sum + d2_c
        mod_dur = -d1_tot / dirty if dirty > 0.0 else 0.0

        out_dirty[i] = dirty
        out_clean[i] = dirty - acc
        out_mod[i] = mod_dur
        out_mac[i] = mod_dur * base
        out_conv[i] = d2_tot / dirty if dirty > 0.0 else 0.0
        out_dv01[i] = mod_dur * dirty * 1e-4

    return BatchOutput(
        dirty_prices=out_dirty,
        clean_prices=out_clean,
        macaulay_durations=out_mac,
        modified_durations=out_mod,
        convexities=out_conv,
        dv01s=out_dv01,
    )


def _generate_synthetic_portfolio(n_bonds: int, seed: int = 42) -> tuple[list[BondSpec], list[date], np.ndarray]:
    """Generate a deterministic diverse portfolio of `n_bonds` for benchmarking."""
    rng = np.random.default_rng(seed)
    base_issue = date(2022, 1, 15)
    settle = date(2025, 6, 15)
    conventions = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.ACT_365F,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY]

    specs: list[BondSpec] = []
    settles: list[date] = []
    ytms = np.empty(n_bonds, dtype=np.float64)

    for i in range(n_bonds):
        tenor_years = int(rng.integers(4, 21))
        shift_days = int(rng.integers(0, 90))
        issue = base_issue + timedelta(days=shift_days)
        maturity = date(issue.year + tenor_years, issue.month, min(issue.day, 28))
        cpn = float(rng.uniform(0.02, 0.10))
        ytm = float(rng.uniform(-0.005, 0.12))
        dc = conventions[i % len(conventions)]
        freq = freqs[i % len(freqs)]

        specs.append(
            BondSpec(
                bond_id=f"SYNTH-{i:06d}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=cpn,
                face_value=100.0,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.FOLLOWING,
                calendar="NONE",
            )
        )
        settles.append(settle)
        ytms[i] = ytm

    return specs, settles, ytms


def run_benchmark(
    n_bonds: int = 20_000,
    seed: int = 42,
    trials: int = 5,
) -> dict[str, object]:
    """Run median-of-N benchmarks separating schedule+pack E2E vs pre-packed kernels."""
    specs, settles, ytms = _generate_synthetic_portfolio(n_bonds=n_bonds, seed=seed)

    t_pack0 = time.perf_counter()
    pack = pack_bond_batch(specs, settles)
    pack_sec = time.perf_counter() - t_pack0

    # Warm up JIT kernels (1-element slice) and time cold compilation transparently
    warm_pack = BatchPack(
        cf_amounts=pack.cf_amounts[:1],
        cf_times=pack.cf_times[:1],
        cf_counts=pack.cf_counts[:1],
        accrued=pack.accrued[:1],
        freqs=pack.freqs[:1],
        coupon_rates=pack.coupon_rates[:1],
    )
    t_jit0 = time.perf_counter()
    _ = price_batch_jit(warm_pack, ytms[:1], parallel=False)
    _ = price_batch_jit(warm_pack, ytms[:1], parallel=True)
    _ = solve_ytm_batch_jit(warm_pack, np.array([100.0]), parallel=False)
    _ = solve_ytm_batch_jit(warm_pack, np.array([100.0]), parallel=True)
    jit_warmup_sec = time.perf_counter() - t_jit0

    # Run warm repeated trials and take median for reproducible timing
    py_times: list[float] = []
    ser_times: list[float] = []
    par_times: list[float] = []
    ytm_ser_times: list[float] = []
    ytm_par_times: list[float] = []

    py_out = None
    ser_out = None
    par_out = None
    ytm_ser = None
    ytm_par = None

    for _ in range(max(1, trials)):
        t0 = time.perf_counter()
        py_out = _price_batch_python_baseline(pack, ytms)
        py_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ser_out = price_batch_jit(pack, ytms, parallel=False)
        ser_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        par_out = price_batch_jit(pack, ytms, parallel=True)
        par_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ytm_ser = solve_ytm_batch_jit(pack, ser_out.clean_prices, parallel=False)
        ytm_ser_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ytm_par = solve_ytm_batch_jit(pack, par_out.clean_prices, parallel=True)
        ytm_par_times.append(time.perf_counter() - t0)

    assert py_out is not None and ser_out is not None and par_out is not None
    assert ytm_ser is not None and ytm_par is not None

    py_sec = float(np.median(py_times))
    ser_sec = float(np.median(ser_times))
    par_sec = float(np.median(par_times))
    ytm_ser_sec = float(np.median(ytm_ser_times))
    ytm_par_sec = float(np.median(ytm_par_times))

    e2e_par_sec = pack_sec + par_sec
    e2e_py_sec = pack_sec + py_sec

    # Measure individual-bond latency distribution (microseconds) across 500 single-bond calls
    single_lat_us: list[float] = []
    for idx in range(min(500, n_bonds)):
        sub = BatchPack(
            cf_amounts=pack.cf_amounts[idx : idx + 1],
            cf_times=pack.cf_times[idx : idx + 1],
            cf_counts=pack.cf_counts[idx : idx + 1],
            accrued=pack.accrued[idx : idx + 1],
            freqs=pack.freqs[idx : idx + 1],
            coupon_rates=pack.coupon_rates[idx : idx + 1],
        )
        y_sub = ytms[idx : idx + 1]
        ts = time.perf_counter_ns()
        _ = price_batch_jit(sub, y_sub, parallel=False)
        te = time.perf_counter_ns()
        single_lat_us.append((te - ts) / 1_000.0)
    lat_arr = np.array(single_lat_us, dtype=np.float64)

    serial_vs_parallel_price_diff = float(np.max(np.abs(ser_out.dirty_prices - par_out.dirty_prices)))
    serial_vs_parallel_ytm_diff = float(np.max(np.abs(ytm_ser - ytm_par)))
    python_vs_jit_diff = float(
        max(
            np.max(np.abs(py_out.dirty_prices - par_out.dirty_prices)),
            np.max(np.abs(py_out.clean_prices - par_out.clean_prices)),
            np.max(np.abs(py_out.macaulay_durations - par_out.macaulay_durations)),
            np.max(np.abs(py_out.modified_durations - par_out.modified_durations)),
            np.max(np.abs(py_out.convexities - par_out.convexities)),
            np.max(np.abs(py_out.dv01s - par_out.dv01s)),
        )
    )
    ytm_roundtrip_err = float(np.max(np.abs(ytms - ytm_par)))

    return {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "numba_version": numba.__version__,
            "numba_threads": int(get_num_threads()),
            "numba_threading_layer": threading_layer(),
            "seed": seed,
        },
        "n_bonds": n_bonds,
        "trials": trials,
        "max_cash_flows_per_bond": int(pack.cf_amounts.shape[1]),
        "pack_schedule_sec": pack_sec,
        "jit_warmup_sec": jit_warmup_sec,
        "end_to_end_parallel_sec": e2e_par_sec,
        "end_to_end_parallel_throughput_bonds_per_sec": n_bonds / e2e_par_sec,
        "end_to_end_python_sec": e2e_py_sec,
        "end_to_end_python_throughput_bonds_per_sec": n_bonds / e2e_py_sec,
        "python_baseline_sec": py_sec,
        "python_throughput_bonds_per_sec": n_bonds / py_sec,
        "numba_serial_sec": ser_sec,
        "numba_serial_throughput_bonds_per_sec": n_bonds / ser_sec,
        "numba_parallel_sec": par_sec,
        "numba_parallel_throughput_bonds_per_sec": n_bonds / par_sec,
        "speedup_parallel_vs_python": py_sec / par_sec,
        "speedup_serial_vs_python": py_sec / ser_sec,
        "ytm_serial_sec": ytm_ser_sec,
        "ytm_parallel_sec": ytm_par_sec,
        "ytm_parallel_throughput_solves_per_sec": n_bonds / ytm_par_sec,
        "amortized_batch_us_per_bond_parallel": (par_sec * 1e6) / n_bonds,
        "single_call_latency_us": {
            "p50": float(np.percentile(lat_arr, 50)),
            "p95": float(np.percentile(lat_arr, 95)),
            "p99": float(np.percentile(lat_arr, 99)),
        },
        "determinism_and_accuracy": {
            "serial_vs_parallel_price_max_diff": serial_vs_parallel_price_diff,
            "serial_vs_parallel_ytm_max_diff": serial_vs_parallel_ytm_diff,
            "python_vs_jit_max_diff": python_vs_jit_diff,
            "ytm_roundtrip_max_err": ytm_roundtrip_err,
        },
    }
