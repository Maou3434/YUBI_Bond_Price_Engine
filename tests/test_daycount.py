"""Day-count convention tests: boundary cases, leap years, ISDA/ICMA & EOM rules."""

from datetime import date

import pytest

from bond_engine.daycount import year_fraction
from bond_engine.types import DayCountConvention


def test_zero_interval_and_invalid_order():
    d = date(2024, 2, 29)
    for conv in DayCountConvention:
        assert year_fraction(d, d, conv) == 0.0
        with pytest.raises(ValueError):
            year_fraction(date(2024, 3, 1), d, conv)


def test_act_360_and_act_365f():
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 182 days (2024 is leap year)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == pytest.approx(182 / 360.0)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == pytest.approx(182 / 365.0)


def test_act_act_isda_leap_boundary_split():
    # Spans 2023 (non-leap, 365) and 2024 (leap, 366)
    d1 = date(2023, 7, 1)
    d2 = date(2024, 7, 1)
    days_2023 = (date(2024, 1, 1) - d1).days  # 184
    days_2024 = (d2 - date(2024, 1, 1)).days  # 182
    expected = days_2023 / 365.0 + days_2024 / 366.0
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
        expected, abs=1e-14
    )


def test_act_act_icma_regular_and_short_long_stubs():
    # Regular semiannual period: always exact 0.5
    d1, d2 = date(2024, 2, 15), date(2024, 8, 15)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    ) == pytest.approx(0.5, abs=1e-14)

    # Short front stub: issue 2024-05-01, first coupon 2024-08-15 (ref 2024-02-15..2024-08-15 = 182 days)
    stub_s, stub_e = date(2024, 5, 1), date(2024, 8, 15)
    ref_s, ref_e = date(2024, 2, 15), date(2024, 8, 15)
    expected_short = (stub_e - stub_s).days / (2 * (ref_e - ref_s).days)
    assert year_fraction(
        stub_s, stub_e, DayCountConvention.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2
    ) == pytest.approx(expected_short, abs=1e-14)

    # Long front stub: 2023-11-15 to 2024-08-15 (ref anchored at 2024-02-15..2024-08-15)
    long_s = date(2023, 11, 15)
    part1 = (date(2024, 2, 15) - long_s).days / (2 * (date(2024, 2, 15) - date(2023, 8, 15)).days)
    part2 = 0.5
    assert year_fraction(
        long_s, stub_e, DayCountConvention.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2
    ) == pytest.approx(part1 + part2, abs=1e-14)


def test_30_360_us_vs_30e_360_february_and_31_rules():
    # Feb 28 (non-leap) to Feb 28 (next non-leap): US treats Feb-end->Feb-end as 360/360 = 1.0,
    # whereas 30E/360 does not adjust Feb 28 -> Feb 28 (still 360/360 here),
    # whereas Feb 28 2023 -> Mar 31 2023 diverges!
    d1 = date(2023, 2, 28)
    d2 = date(2023, 3, 31)
    # 30/360 US: Feb 28 -> d1=30, and since d1>=30 and d2==31 -> d2=30 => (30 + 30 - 30)/360 = 30/360
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == pytest.approx(30 / 360.0)
    # 30E/360: d1 stays 28, d2 clamped to 30 => (30 + 30 - 28)/360 = 32/360
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_E_360) == pytest.approx(32 / 360.0)

    # 30E/360 ISDA: Feb end adjusts to 30 unless d2 is maturity date
    assert year_fraction(
        d1, date(2023, 2, 28), DayCountConvention.THIRTY_E_360_ISDA, is_maturity=False
    ) == 0.0
    d_start = date(2023, 1, 31)
    d_feb = date(2023, 2, 28)
    assert year_fraction(
        d_start, d_feb, DayCountConvention.THIRTY_E_360_ISDA, is_maturity=False
    ) == pytest.approx(30 / 360.0)
    assert year_fraction(
        d_start, d_feb, DayCountConvention.THIRTY_E_360_ISDA, is_maturity=True
    ) == pytest.approx(28 / 360.0)
