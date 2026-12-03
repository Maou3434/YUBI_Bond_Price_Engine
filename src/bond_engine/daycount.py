"""Exact ISDA / ICMA day-count fraction calculations."""

from __future__ import annotations

import calendar
from datetime import date

from bond_engine.types import DayCountConvention


def is_leap_year(year: int) -> bool:
    """Gregorian leap-year test."""
    return calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Number of calendar days in (year, month)."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add signed integer months to `d`, optionally preserving End-of-Month."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _act_act_isda(d1: date, d2: date) -> float:
    """ISDA 2006 Section 4.16(b): split across calendar year boundaries (/365 vs /366)."""
    if d1.year == d2.year:
        denom = 366.0 if is_leap_year(d1.year) else 365.0
        return (d2 - d1).days / denom

    y1_end = date(d1.year + 1, 1, 1)
    y2_start = date(d2.year, 1, 1)
    first_denom = 366.0 if is_leap_year(d1.year) else 365.0
    last_denom = 366.0 if is_leap_year(d2.year) else 365.0

    first_part = (y1_end - d1).days / first_denom
    full_years = float(d2.year - d1.year - 1)
    last_part = (d2 - y2_start).days / last_denom
    return first_part + full_years + last_part


def _act_act_icma(
    d1: date,
    d2: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int,
) -> float:
    """ICMA Rule 251 (ISMA) actual/actual day count with notional-period stepping for stubs."""
    if frequency <= 0:
        # Zero-coupon fallback to ACT/365F when no coupon period exists
        return (d2 - d1).days / 365.0

    months = 12 // frequency
    if ref_start is None and ref_end is None:
        ref_start = d1
        ref_end = add_months(d1, months, preserve_eom=is_end_of_month(d1))
    elif ref_start is None:
        assert ref_end is not None
        ref_start = add_months(ref_end, -months, preserve_eom=is_end_of_month(ref_end))
    elif ref_end is None:
        ref_end = add_months(ref_start, months, preserve_eom=is_end_of_month(ref_start))

    if d1 >= ref_start and d2 <= ref_end:
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("Invalid reference period for ACT/ACT ICMA.")
        return (d2 - d1).days / (frequency * ref_days)

    # Irregular long period spanning multiple notional periods:
    # Step notional periods anchored at ref_start/ref_end to sum exact fractional periods.
    eom = is_end_of_month(ref_end)
    total = 0.0
    cur_start = ref_start
    cur_end = ref_end

    # Roll backward if d1 precedes ref_start (typical long front stub anchored at ref_end)
    if d1 < ref_start:
        # Collect notional sub-periods moving backward until cur_start <= d1
        periods: list[tuple[date, date]] = [(cur_start, cur_end)]
        while d1 < cur_start:
            next_end = cur_start
            next_start = add_months(next_end, -months, preserve_eom=eom)
            periods.append((next_start, next_end))
            cur_start = next_start
        for p_start, p_end in periods:
            s = max(d1, p_start)
            e = min(d2, p_end)
            if e > s:
                total += (e - s).days / (frequency * (p_end - p_start).days)
        return total

    # Otherwise d2 > ref_end: step forward from ref_start
    cur_start = ref_start
    cur_end = ref_end
    while cur_start < d2:
        s = max(d1, cur_start)
        e = min(d2, cur_end)
        if e > s:
            total += (e - s).days / (frequency * (cur_end - cur_start).days)
        cur_start = cur_end
        cur_end = add_months(cur_start, months, preserve_eom=eom)
    return total


def _thirty_360_us(d1: date, d2: date) -> float:
    """30/360 US (Bond Basis, ISDA 2006 4.16(f) / QuantLib Thirty360::USA)."""
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    feb_end_1 = m1 == 2 and day1 == days_in_month(y1, 2)
    feb_end_2 = m2 == 2 and day2 == days_in_month(y2, 2)

    if feb_end_1 and feb_end_2:
        day2 = 30
    if feb_end_1:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    return (360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)) / 360.0


def _thirty_e_360(d1: date, d2: date) -> float:
    """30E/360 Eurobond basis."""
    day1 = 30 if d1.day == 31 else d1.day
    day2 = 30 if d2.day == 31 else d2.day
    return (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    ) / 360.0


def _thirty_e_360_isda(d1: date, d2: date, is_maturity: bool) -> float:
    """30E/360 ISDA (ISDA 2006 Section 4.16(h))."""
    day1 = 30 if (d1.day == 31 or (d1.month == 2 and is_end_of_month(d1))) else d1.day
    day2 = (
        30
        if (
            d2.day == 31
            or (d2.month == 2 and is_end_of_month(d2) and not is_maturity)
        )
        else d2.day
    )
    return (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    ) / 360.0


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
    is_maturity: bool = False,
) -> float:
    """Compute day-count year fraction between `d1` and `d2` (d1 <= d2)."""
    if d2 < d1:
        raise ValueError(f"d2 ({d2}) must be >= d1 ({d1}).")
    if d1 == d2:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (d2 - d1).days / 360.0
    if convention == DayCountConvention.ACT_365F:
        return (d2 - d1).days / 365.0
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(d1, d2, ref_start, ref_end, frequency)
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(d1, d2, is_maturity=is_maturity)

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
