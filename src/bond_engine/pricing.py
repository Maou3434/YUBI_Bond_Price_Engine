"""Deterministic bond pricing, accrued interest, hybrid YTM/Z-spread solvers, and risk metrics."""

from __future__ import annotations

import math
from datetime import date

from bond_engine.calendars import get_calendar
from bond_engine.curve import YieldCurve
from bond_engine.daycount import year_fraction
from bond_engine.schedule import generate_cash_flows
from bond_engine.types import (
    BondSpec,
    BondType,
    CashFlow,
    Compounding,
    DayCountConvention,
    Frequency,
    PricingResult,
)


def neumaier_sum(values: list[float] | tuple[float, ...]) -> float:
    """Neumaier compensated summation for deterministic floating-point accumulation."""
    total = 0.0
    comp = 0.0
    for x in values:
        t = total + x
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
    return total + comp


def _discount_periods(
    spec: BondSpec,
    settlement_date: date,
    future_flows: list[CashFlow],
) -> list[float]:
    """Compute cumulative year fractions from `settlement_date` to each future cash flow.

    Uses sequential period stepping anchored at each cash flow's reference period so
    ACT/ACT ICMA and irregular stubs compound consistently across coupon boundaries.
    """
    freq_int = int(spec.frequency) if spec.frequency != Frequency.ZERO else 1
    times: list[float] = []
    if not future_flows:
        return times

    prev_d = settlement_date
    cum_t = 0.0
    for cf in future_flows:
        target_d = cf.payment_date
        if target_d < prev_d:
            target_d = prev_d
        dt = year_fraction(
            prev_d,
            target_d,
            spec.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=freq_int,
            is_maturity=cf.is_maturity,
        )
        cum_t += dt
        times.append(cum_t)
        prev_d = target_d
    return times


def _effective_future_flows(
    spec: BondSpec,
    settlement_date: date,
    cash_flows: list[CashFlow],
) -> tuple[list[CashFlow], float, bool]:
    """Return `(future_cash_flows, accrued_interest, is_ex_dividend)` at `settlement_date`."""
    if settlement_date >= spec.maturity_date:
        return [], 0.0, False

    if spec.bond_type == BondType.ZERO_COUPON or spec.frequency == Frequency.ZERO:
        future = [cf for cf in cash_flows if cf.payment_date > settlement_date]
        return future, 0.0, False

    freq_int = int(spec.frequency)
    cal = get_calendar(spec.calendar)

    # Identify the first unpaid coupon period (payment_date > settlement_date) whose
    # accrual has already started. Matching on payment_date > settlement_date rather
    # than accrual_end > settlement_date prevents a $coupon jump during weekend/holiday
    # payment lags where accrual_end <= settlement_date < payment_date.
    current_cf: CashFlow | None = None
    for cf in cash_flows:
        if cf.payment_date > settlement_date:
            if cf.accrual_start <= settlement_date:
                current_cf = cf
            break

    if current_cf is None:
        # Settlement before issue/dated_date: no accrued interest yet, all cash flows are future.
        future = [cf for cf in cash_flows if cf.payment_date > settlement_date]
        return future, 0.0, False

    is_ex_div = False
    if spec.ex_dividend_days > 0:
        ex_div_cutoff = cal.advance_business_days(
            current_cf.payment_date, -spec.ex_dividend_days
        )
        if settlement_date >= ex_div_cutoff:
            is_ex_div = True

    if is_ex_div:
        # Buyer does not receive the impending coupon; accrued interest is negative
        # for the remaining accrual days until accrual_end.
        accrual_point = min(settlement_date, current_cf.accrual_end)
        rem_dcf = year_fraction(
            accrual_point,
            current_cf.accrual_end,
            spec.day_count,
            ref_start=current_cf.ref_start,
            ref_end=current_cf.ref_end,
            frequency=freq_int,
            is_maturity=current_cf.is_maturity,
        )
        accrued = -current_cf.notional_before * current_cf.coupon_rate * rem_dcf
        # Exclude the impending coupon from buyer's cash flows (keep principal if any at maturity).
        future: list[CashFlow] = []
        for cf in cash_flows:
            if cf is current_cf:
                if cf.principal_amount > 0.0:
                    future.append(
                        CashFlow(
                            accrual_start=cf.accrual_start,
                            accrual_end=cf.accrual_end,
                            payment_date=cf.payment_date,
                            ref_start=cf.ref_start,
                            ref_end=cf.ref_end,
                            coupon_amount=0.0,
                            principal_amount=cf.principal_amount,
                            notional_before=cf.notional_before,
                            coupon_rate=0.0,
                            is_maturity=cf.is_maturity,
                        )
                    )
            elif cf.payment_date > settlement_date:
                future.append(cf)
        return future, accrued, True

    accrual_point = min(settlement_date, current_cf.accrual_end)
    accrued_dcf = year_fraction(
        current_cf.accrual_start,
        accrual_point,
        spec.day_count,
        ref_start=current_cf.ref_start,
        ref_end=current_cf.ref_end,
        frequency=freq_int,
        is_maturity=current_cf.is_maturity,
    )
    accrued = current_cf.notional_before * current_cf.coupon_rate * accrued_dcf
    future = [cf for cf in cash_flows if cf.payment_date > settlement_date]
    return future, accrued, False


def accrued_interest(
    spec: BondSpec,
    settlement_date: date,
    cash_flows: list[CashFlow] | None = None,
) -> tuple[float, bool]:
    """Compute accrued interest and ex-dividend status as of `settlement_date`."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)
    _, accrued, is_ex_div = _effective_future_flows(spec, settlement_date, cfs)
    return accrued, is_ex_div


def _pv_and_derivatives(
    amounts: list[float],
    times: list[float],
    ytm: float,
    freq: int,
    compounding: Compounding,
) -> tuple[float, float, float]:
    """Return `(dirty_price, dP/dy, d2P/dy2)` using Neumaier compensated summation."""
    if compounding == Compounding.CONTINUOUS:
        pv_terms: list[float] = []
        d1_terms: list[float] = []
        d2_terms: list[float] = []
        for c, t in zip(amounts, times):
            df = math.exp(-ytm * t)
            pv = c * df
            pv_terms.append(pv)
            d1_terms.append(-t * pv)
            d2_terms.append((t * t) * pv)
        return neumaier_sum(pv_terms), neumaier_sum(d1_terms), neumaier_sum(d2_terms)

    if compounding == Compounding.SIMPLE:
        pv_terms = []
        d1_terms = []
        d2_terms = []
        for c, t in zip(amounts, times):
            denom = 1.0 + ytm * t
            if denom <= 0.0:
                raise ValueError("Yield produces non-positive simple discount factor.")
            pv = c / denom
            pv_terms.append(pv)
            d1_terms.append(-c * t / (denom * denom))
            d2_terms.append(2.0 * c * t * t / (denom * denom * denom))
        return neumaier_sum(pv_terms), neumaier_sum(d1_terms), neumaier_sum(d2_terms)

    # Periodic compounding: DF(t) = (1 + y / f)^(-f * t)
    f = float(freq if freq > 0 else 2)
    base = 1.0 + ytm / f
    if base <= 0.0:
        raise ValueError(f"Yield {ytm} <= -{f} produces invalid periodic discount base.")
    inv_base = 1.0 / base
    inv_base2 = inv_base * inv_base

    pv_terms = []
    d1_terms = []
    d2_terms = []
    for c, t in zip(amounts, times):
        n = f * t
        df = base ** (-n)
        pv = c * df
        pv_terms.append(pv)
        d1_terms.append(-t * pv * inv_base)
        d2_terms.append(t * (t + 1.0 / f) * pv * inv_base2)
    return neumaier_sum(pv_terms), neumaier_sum(d1_terms), neumaier_sum(d2_terms)


def price_from_yield(
    spec: BondSpec,
    settlement_date: date,
    ytm: float,
    cash_flows: list[CashFlow] | None = None,
    compounding: Compounding = Compounding.COMPOUNDED,
) -> tuple[float, float, float]:
    """Compute `(dirty_price, clean_price, accrued_interest)` for a given YTM."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)
    future, accrued, _ = _effective_future_flows(spec, settlement_date, cfs)
    if not future:
        return 0.0, 0.0, 0.0

    times = _discount_periods(spec, settlement_date, future)
    amounts = [cf.total_amount for cf in future]
    freq_int = int(spec.frequency) if spec.frequency != Frequency.ZERO else 2

    dirty, _, _ = _pv_and_derivatives(amounts, times, ytm, freq_int, compounding)
    clean = dirty - accrued
    return dirty, clean, accrued


def _brent_root(
    fn,
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Safeguarded Brent's method root-finder guaranteed to converge on bracket [a, b]."""
    fa = fn(a)
    fb = fn(b)
    if abs(fa) <= tol:
        return a
    if abs(fb) <= tol:
        return b
    if fa * fb > 0.0:
        raise ValueError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")

    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa

    c, fc = a, fa
    mflag = True
    d = 0.0

    for _ in range(max_iter):
        if abs(fb) <= tol or abs(b - a) <= tol * (1.0 + abs(b)):
            return b

        if fa != fc and fb != fc:
            # Inverse quadratic interpolation
            s = (
                (a * fb * fc) / ((fa - fb) * (fa - fc))
                + (b * fa * fc) / ((fb - fa) * (fb - fc))
                + (c * fa * fb) / ((fc - fa) * (fc - fb))
            )
        else:
            # Secant step
            s = b - fb * (b - a) / (fb - fa)

        cond1 = not ((3.0 * a + b) / 4.0 <= s <= b or b <= s <= (3.0 * a + b) / 4.0)
        cond2 = mflag and abs(s - b) >= abs(b - c) / 2.0
        cond3 = (not mflag) and abs(s - b) >= abs(c - d) / 2.0
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol

        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False

        fs = fn(s)
        d = c
        c, fc = b, fb

        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs

        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa

    return b


def yield_from_price(
    spec: BondSpec,
    settlement_date: date,
    target_price: float,
    is_clean: bool = True,
    cash_flows: list[CashFlow] | None = None,
    compounding: Compounding = Compounding.COMPOUNDED,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve YTM from clean or dirty price via safeguarded Newton-Raphson + Brent fallback."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)
    future, accrued, _ = _effective_future_flows(spec, settlement_date, cfs)
    if not future:
        raise ValueError("Cannot solve YTM on or after maturity with no remaining cash flows.")

    target_dirty = target_price + accrued if is_clean else target_price
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}.")

    times = _discount_periods(spec, settlement_date, future)
    amounts = [cf.total_amount for cf in future]
    freq_int = int(spec.frequency) if spec.frequency != Frequency.ZERO else 2

    if compounding == Compounding.COMPOUNDED:
        y_min_hard = -float(freq_int) + 1e-4
    elif compounding == Compounding.SIMPLE:
        max_t = max(times)
        y_min_hard = (-1.0 / max_t) + 1e-4 if max_t > 0.0 else -10.0
    else:
        y_min_hard = -10.0

    def obj(y: float) -> float:
        pv, _, _ = _pv_and_derivatives(amounts, times, y, freq_int, compounding)
        return pv - target_dirty

    # Phase 1: Safeguarded Newton-Raphson initialized at current coupon rate (clamped)
    y = max(y_min_hard + 0.01, min(1.0, spec.coupon_rate))
    for _ in range(25):
        pv, dp, _ = _pv_and_derivatives(amounts, times, y, freq_int, compounding)
        diff = pv - target_dirty
        if abs(diff) <= tol:
            return y
        if abs(dp) <= 1e-14:
            break
        y_next = y - diff / dp
        if y_next <= y_min_hard or y_next > 20.0 or not math.isfinite(y_next):
            break
        if abs(y_next - y) <= tol * (1.0 + abs(y)):
            # Confirm residual at candidate
            pv_next, _, _ = _pv_and_derivatives(amounts, times, y_next, freq_int, compounding)
            if abs(pv_next - target_dirty) <= tol * 10.0:
                return y_next
        y = y_next

    # Phase 2: Bracket expansion + Brent's method fallback for guaranteed convergence
    lo = max(y_min_hard + 1e-4, -0.5)
    while obj(lo) < 0.0:
        next_lo = 0.5 * (lo + y_min_hard)
        if abs(next_lo - lo) < 1e-9:
            break
        lo = next_lo

    hi = 0.10
    while obj(hi) > 0.0 and hi < 100.0:
        hi *= 2.0

    return _brent_root(obj, lo, hi, tol=tol, max_iter=max_iter)


def risk_metrics(
    spec: BondSpec,
    settlement_date: date,
    ytm: float,
    cash_flows: list[CashFlow] | None = None,
    compounding: Compounding = Compounding.COMPOUNDED,
    bump_bps: float = 1.0,
) -> dict[str, float]:
    """Compute Macaulay Duration, Modified Duration, Effective Duration, Convexity, and DV01."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)
    future, _, _ = _effective_future_flows(spec, settlement_date, cfs)
    if not future:
        return {
            "macaulay_duration": 0.0,
            "modified_duration": 0.0,
            "effective_duration": 0.0,
            "convexity": 0.0,
            "dv01": 0.0,
        }

    times = _discount_periods(spec, settlement_date, future)
    amounts = [cf.total_amount for cf in future]
    freq_int = int(spec.frequency) if spec.frequency != Frequency.ZERO else 2

    dirty, d1, d2 = _pv_and_derivatives(amounts, times, ytm, freq_int, compounding)
    if dirty <= 0.0:
        raise ValueError("Dirty price must be positive for risk metrics.")

    modified_dur = -d1 / dirty
    if compounding == Compounding.COMPOUNDED:
        macaulay_dur = modified_dur * (1.0 + ytm / float(freq_int))
    elif compounding == Compounding.CONTINUOUS:
        macaulay_dur = modified_dur
    else:
        # Weighted average time under simple discounting
        weighted = [c * t / (1.0 + ytm * t) for c, t in zip(amounts, times)]
        macaulay_dur = neumaier_sum(weighted) / dirty

    convexity = d2 / dirty
    dv01 = modified_dur * dirty * 1e-4  # Price change per 1 bp (0.0001) yield move

    dy = bump_bps * 1e-4
    p_up, _, _ = price_from_yield(spec, settlement_date, ytm + dy, cfs, compounding)
    p_dn, _, _ = price_from_yield(spec, settlement_date, ytm - dy, cfs, compounding)
    effective_dur = (p_dn - p_up) / (2.0 * dirty * dy)

    return {
        "macaulay_duration": macaulay_dur,
        "modified_duration": modified_dur,
        "effective_duration": effective_dur,
        "convexity": convexity,
        "dv01": dv01,
    }


def price_from_curve(
    spec: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    z_spread: float = 0.0,
    cash_flows: list[CashFlow] | None = None,
) -> tuple[float, float, float]:
    """Discount cash flows using spot curve + continuously compounded Z-spread."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)
    future, accrued, _ = _effective_future_flows(spec, settlement_date, cfs)
    if not future:
        return 0.0, 0.0, 0.0

    # Time on the spot curve from valuation/settlement date (ACT/365F standard curve tenor)
    pv_terms: list[float] = []
    for cf in future:
        t = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
        df = curve.discount_factor(t) * math.exp(-z_spread * t)
        pv_terms.append(cf.total_amount * df)
    dirty = neumaier_sum(pv_terms)
    return dirty, dirty - accrued, accrued


def solve_z_spread(
    spec: BondSpec,
    settlement_date: date,
    target_clean_price: float,
    curve: YieldCurve,
    cash_flows: list[CashFlow] | None = None,
    tol: float = 1e-12,
) -> float:
    """Solve continuously compounded Z-spread over `curve` matching `target_clean_price`."""
    cfs = cash_flows if cash_flows is not None else generate_cash_flows(spec)

    def obj(z: float) -> float:
        _, clean, _ = price_from_curve(spec, settlement_date, curve, z_spread=z, cash_flows=cfs)
        return clean - target_clean_price

    lo, hi = -0.5, 0.5
    while obj(lo) < 0.0 and lo > -5.0:
        lo *= 2.0
    while obj(hi) > 0.0 and hi < 5.0:
        hi *= 2.0
    return _brent_root(obj, lo, hi, tol=tol)


def price_bond(
    spec: BondSpec,
    settlement_date: date,
    *,
    ytm: float | None = None,
    clean_price: float | None = None,
    curve: YieldCurve | None = None,
    index_rate: float | None = None,
    compounding: Compounding = Compounding.COMPOUNDED,
) -> PricingResult:
    """Unified bond valuation entry point supporting YTM, clean price, or spot-curve input."""
    cfs = generate_cash_flows(spec, index_rate=index_rate)
    _, accrued, is_ex_div = _effective_future_flows(spec, settlement_date, cfs)

    z_spread: float | None = None
    if ytm is not None:
        dirty, clean, accrued = price_from_yield(spec, settlement_date, ytm, cfs, compounding)
        solved_ytm = ytm
        if curve is not None:
            z_spread = solve_z_spread(spec, settlement_date, clean, curve, cfs)
    elif clean_price is not None:
        clean = clean_price
        dirty = clean + accrued
        solved_ytm = yield_from_price(
            spec, settlement_date, clean, is_clean=True, cash_flows=cfs, compounding=compounding
        )
        if curve is not None:
            z_spread = solve_z_spread(spec, settlement_date, clean, curve, cfs)
    elif curve is not None:
        dirty, clean, accrued = price_from_curve(spec, settlement_date, curve, z_spread=0.0, cash_flows=cfs)
        solved_ytm = yield_from_price(
            spec, settlement_date, clean, is_clean=True, cash_flows=cfs, compounding=compounding
        )
        z_spread = 0.0
    else:
        raise ValueError("Provide at least one of `ytm`, `clean_price`, or `curve`.")

    metrics = risk_metrics(spec, settlement_date, solved_ytm, cfs, compounding)
    current_yield = (
        (spec.coupon_rate * spec.face_value) / clean if clean > 0.0 else 0.0
    )

    return PricingResult(
        bond_id=spec.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=solved_ytm,
        current_yield=current_yield,
        macaulay_duration=metrics["macaulay_duration"],
        modified_duration=metrics["modified_duration"],
        effective_duration=metrics["effective_duration"],
        convexity=metrics["convexity"],
        dv01=metrics["dv01"],
        z_spread=z_spread,
        is_ex_dividend=is_ex_div,
        cash_flows=tuple(cfs),
    )
