"""Cash-flow schedule, calendar roll, stub, amortizing, step-up, floating & ex-div tests."""

from datetime import date

import pytest

from bond_engine.calendars import get_calendar
from bond_engine.pricing import accrued_interest
from bond_engine.schedule import generate_cash_flows, generate_schedule
from bond_engine.types import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)


def test_calendar_modified_following_month_boundary():
    cal = get_calendar("USNY")
    # 2025-05-31 is Saturday -> Following would cross into June (2025-06-02),
    # so Modified Following rolls back to Friday 2025-05-30.
    d = date(2025, 5, 31)
    assert cal.adjust(d, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)


def test_all_four_stub_types():
    issue = date(2024, 2, 10)
    maturity = date(2025, 11, 15)

    for stub_type in StubType:
        spec = BondSpec(
            bond_id=f"STUB-{stub_type.value}",
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=0.06,
            frequency=Frequency.SEMIANNUAL,
            stub_type=stub_type,
        )
        sched = generate_schedule(spec)
        assert sched[0][0] == issue
        assert sched[-1][1] == maturity
        # Ensure contiguous non-overlapping accrual intervals
        for i in range(len(sched) - 1):
            assert sched[i][1] == sched[i + 1][0]


def test_accrual_vs_payment_date_separation():
    # 2025-02-15 is Saturday; accrual_end stays 2025-02-15 while payment_date rolls to 2025-02-18 (Mon is Presidents' Day!)
    spec = BondSpec(
        bond_id="SEP-TEST",
        issue_date=date(2024, 8, 15),
        maturity_date=date(2025, 8, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        calendar="USNY",
    )
    cfs = generate_cash_flows(spec)
    assert cfs[0].accrual_end == date(2025, 2, 15)
    # 2025-02-17 is Washington's Birthday (3rd Monday of Feb), so payment moves to Feb 18
    assert cfs[0].payment_date == date(2025, 2, 18)
    assert cfs[0].coupon_amount == pytest.approx(3.0, abs=1e-12)


def test_amortizing_step_up_and_floating_bonds():
    amort_spec = BondSpec(
        bond_id="AMORT",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_rate=0.08,
        face_value=100.0,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
        bond_type=BondType.AMORTIZING,
        amortization_schedule=((date(2025, 1, 1), 0.4), (date(2026, 1, 1), 0.6)),
    )
    amort_cfs = generate_cash_flows(amort_spec)
    assert amort_cfs[0].notional_before == pytest.approx(100.0)
    assert amort_cfs[0].principal_amount == pytest.approx(40.0)
    assert amort_cfs[0].coupon_amount == pytest.approx(8.0)
    assert amort_cfs[1].notional_before == pytest.approx(60.0)
    assert amort_cfs[1].principal_amount == pytest.approx(60.0)
    assert amort_cfs[1].coupon_amount == pytest.approx(4.8)

    step_spec = BondSpec(
        bond_id="STEP",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
        bond_type=BondType.STEP_UP,
        step_up_schedule=((date(2025, 1, 1), 0.07), (date(2026, 1, 1), 0.09)),
    )
    step_cfs = generate_cash_flows(step_spec)
    assert [round(cf.coupon_amount, 6) for cf in step_cfs] == [5.0, 7.0, 109.0 - 100.0]

    frn_spec = BondSpec(
        bond_id="FRN",
        issue_date=date(2024, 1, 1),
        maturity_date=date(2025, 1, 1),
        coupon_rate=0.05,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
        bond_type=BondType.FLOATING,
        spread=0.015,
        floor_rate=0.04,
        cap_rate=0.07,
    )
    assert generate_cash_flows(frn_spec, index_rate=0.08)[0].coupon_rate == pytest.approx(0.07)
    assert generate_cash_flows(frn_spec, index_rate=0.01)[0].coupon_rate == pytest.approx(0.04)


def test_ex_dividend_negative_accrued():
    spec = BondSpec(
        bond_id="EXDIV",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        calendar="WEEKEND_ONLY",
        ex_dividend_days=7,
    )
    # Just before July 15, 2025 coupon (within 7 business days) -> negative accrued
    acc, is_ex = accrued_interest(spec, date(2025, 7, 10))
    assert is_ex is True
    assert acc < 0.0

    # Well before ex-dividend window -> positive accrued
    acc2, is_ex2 = accrued_interest(spec, date(2025, 5, 15))
    assert is_ex2 is False
    assert acc2 > 0.0
