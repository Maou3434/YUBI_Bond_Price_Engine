"""Cash-flow schedule generation separating accrual dates from payment dates."""

from __future__ import annotations

from datetime import date

from bond_engine.calendars import get_calendar
from bond_engine.daycount import add_months, is_end_of_month, year_fraction
from bond_engine.types import BondSpec, BondType, CashFlow, Frequency, StubType


def _backward_dates(
    start: date, end: date, months: int, preserve_eom: bool, long_stub: bool
) -> list[tuple[date, date, date, date]]:
    """Generate unadjusted (accrual_start, accrual_end, ref_start, ref_end) backward from `end`."""
    eom = preserve_eom and is_end_of_month(end)
    anchors: list[date] = [end]
    k = 1
    while True:
        prev = add_months(end, -k * months, preserve_eom=eom)
        if prev <= start:
            break
        anchors.append(prev)
        k += 1

    # anchors is descending: [end, c_{m-1}, ..., c_1]
    anchors.reverse()
    # Now anchors is ascending: [c_1, ..., c_{m-1}, end]
    if long_stub and len(anchors) >= 2 and start < anchors[0]:
        # Merge initial short stub with the following regular period into one long front stub.
        # Keep the notional regular reference period [ref_start, ref_end] = [anchors[0] - months, anchors[0]]
        # or [anchors[0], anchors[1]] for ICMA stub rules.
        first_regular_end = anchors[1]
        notional_start = add_months(anchors[0], -months, preserve_eom=eom)
        periods: list[tuple[date, date, date, date]] = [
            (start, first_regular_end, notional_start, anchors[0])
        ]
        for idx in range(1, len(anchors) - 1):
            p_s, p_e = anchors[idx], anchors[idx + 1]
            periods.append((p_s, p_e, p_s, p_e))
        return periods

    periods = []
    if start < anchors[0]:
        # Short front stub: reference period is the notional full period ending at anchors[0]
        ref_start = add_months(anchors[0], -months, preserve_eom=eom)
        periods.append((start, anchors[0], ref_start, anchors[0]))
    for idx in range(len(anchors) - 1):
        p_s, p_e = anchors[idx], anchors[idx + 1]
        periods.append((p_s, p_e, p_s, p_e))
    return periods


def _forward_dates(
    start: date, end: date, months: int, preserve_eom: bool, long_stub: bool
) -> list[tuple[date, date, date, date]]:
    """Generate unadjusted (accrual_start, accrual_end, ref_start, ref_end) forward from `start`."""
    eom = preserve_eom and is_end_of_month(start)
    anchors: list[date] = [start]
    k = 1
    while True:
        nxt = add_months(start, k * months, preserve_eom=eom)
        if nxt >= end:
            break
        anchors.append(nxt)
        k += 1

    if long_stub and len(anchors) >= 2 and anchors[-1] < end:
        # Merge trailing short stub with the preceding regular period into a long back stub.
        last_regular_start = anchors[-2]
        notional_end = add_months(anchors[-1], months, preserve_eom=eom)
        periods: list[tuple[date, date, date, date]] = []
        for idx in range(len(anchors) - 2):
            p_s, p_e = anchors[idx], anchors[idx + 1]
            periods.append((p_s, p_e, p_s, p_e))
        periods.append((last_regular_start, end, last_regular_start, anchors[-1]))
        # Ensure ref_end reflects full notional end if needed by multi-period stepping
        _ = notional_end
        return periods

    periods = []
    for idx in range(len(anchors) - 1):
        p_s, p_e = anchors[idx], anchors[idx + 1]
        periods.append((p_s, p_e, p_s, p_e))
    if anchors[-1] < end:
        ref_end = add_months(anchors[-1], months, preserve_eom=eom)
        periods.append((anchors[-1], end, anchors[-1], ref_end))
    return periods


def generate_schedule(spec: BondSpec) -> list[tuple[date, date, date, date, date]]:
    """Return `(accrual_start, accrual_end, payment_date, ref_start, ref_end)` tuples."""
    accrual_origin = spec.dated_date or spec.issue_date
    if spec.maturity_date <= accrual_origin:
        raise ValueError("maturity_date must be strictly after issue/dated_date.")

    cal = get_calendar(spec.calendar)

    if spec.bond_type == BondType.ZERO_COUPON or spec.frequency == Frequency.ZERO:
        pay_date = cal.adjust(spec.maturity_date, spec.business_day_convention)
        return [(accrual_origin, spec.maturity_date, pay_date, accrual_origin, spec.maturity_date)]

    months = 12 // int(spec.frequency)
    long_stub = spec.stub_type in (StubType.LONG_FRONT, StubType.LONG_BACK)
    if spec.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        raw_periods = _forward_dates(
            accrual_origin, spec.maturity_date, months, spec.end_of_month, long_stub
        )
    else:
        raw_periods = _backward_dates(
            accrual_origin, spec.maturity_date, months, spec.end_of_month, long_stub
        )

    out: list[tuple[date, date, date, date, date]] = []
    for acc_s, acc_e, ref_s, ref_e in raw_periods:
        pay_d = cal.adjust(acc_e, spec.business_day_convention)
        out.append((acc_s, acc_e, pay_d, ref_s, ref_e))
    return out


def _effective_coupon_rate(
    spec: BondSpec, accrual_start: date, index_rate: float | None
) -> float:
    """Resolve coupon rate for fixed, step-up, or floating-rate periods."""
    if spec.bond_type == BondType.ZERO_COUPON or spec.frequency == Frequency.ZERO:
        return 0.0

    if spec.bond_type == BondType.STEP_UP and spec.step_up_schedule:
        rate = spec.coupon_rate
        for eff_date, step_rate in sorted(spec.step_up_schedule, key=lambda x: x[0]):
            if accrual_start >= eff_date:
                rate = step_rate
        return rate

    if spec.bond_type == BondType.FLOATING:
        base = spec.coupon_rate if index_rate is None else index_rate
        rate = base + spec.spread
        if spec.floor_rate is not None:
            rate = max(spec.floor_rate, rate)
        if spec.cap_rate is not None:
            rate = min(spec.cap_rate, rate)
        return rate

    return spec.coupon_rate


def generate_cash_flows(
    spec: BondSpec, index_rate: float | None = None
) -> list[CashFlow]:
    """Generate full contractual cash-flow schedule with unadjusted accrual & adjusted payment dates."""
    periods = generate_schedule(spec)
    n_periods = len(periods)
    freq_int = int(spec.frequency) if spec.frequency != Frequency.ZERO else 1

    # Amortization fractions sorted by date; fractions represent share of initial face_value repaid
    amort_entries = sorted(spec.amortization_schedule, key=lambda x: x[0])
    total_amort_scheduled = sum(frac for _, frac in amort_entries)
    if total_amort_scheduled > 1.0 + 1e-12:
        raise ValueError("Amortization schedule fractions cannot exceed 1.0.")

    remaining_notional = spec.face_value
    used_amort_idx: set[int] = set()
    cash_flows: list[CashFlow] = []

    for idx, (acc_s, acc_e, pay_d, ref_s, ref_e) in enumerate(periods):
        is_mat = idx == n_periods - 1
        notional_before = remaining_notional

        if spec.bond_type == BondType.ZERO_COUPON or spec.frequency == Frequency.ZERO:
            coupon_amt = 0.0
            rate = 0.0
        else:
            rate = _effective_coupon_rate(spec, acc_s, index_rate)
            dcf = year_fraction(
                acc_s,
                acc_e,
                spec.day_count,
                ref_start=ref_s,
                ref_end=ref_e,
                frequency=freq_int,
                is_maturity=is_mat,
            )
            coupon_amt = notional_before * rate * dcf

        principal_amt = 0.0
        if spec.bond_type == BondType.AMORTIZING and amort_entries:
            for a_idx, (a_date, a_frac) in enumerate(amort_entries):
                if a_idx not in used_amort_idx and a_date <= acc_e:
                    principal_amt += spec.face_value * a_frac
                    used_amort_idx.add(a_idx)
            if is_mat:
                # Any residual principal is redeemed at maturity so full face value is repaid.
                principal_amt = max(principal_amt, remaining_notional)
                if principal_amt > remaining_notional:
                    principal_amt = remaining_notional
        elif is_mat:
            principal_amt = remaining_notional

        remaining_notional = max(0.0, remaining_notional - principal_amt)
        cash_flows.append(
            CashFlow(
                accrual_start=acc_s,
                accrual_end=acc_e,
                payment_date=pay_d,
                ref_start=ref_s,
                ref_end=ref_e,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                notional_before=notional_before,
                coupon_rate=rate,
                is_maturity=is_mat,
            )
        )

    return cash_flows
