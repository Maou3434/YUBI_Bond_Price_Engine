"""Independent external differential oracle tests against QuantLib."""

from datetime import date

import pytest
import QuantLib as ql

from bond_engine.daycount import year_fraction
from bond_engine.pricing import price_bond, price_from_yield, yield_from_price
from bond_engine.types import (
    BondSpec,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_dc(conv: DayCountConvention) -> ql.DayCounter:
    mapping = {
        DayCountConvention.ACT_360: ql.Actual360(),
        DayCountConvention.ACT_365F: ql.Actual365Fixed(),
        DayCountConvention.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCountConvention.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
        DayCountConvention.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
        DayCountConvention.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCountConvention.THIRTY_E_360_ISDA: ql.Thirty360(ql.Thirty360.ISDA),
    }
    return mapping[conv]


@pytest.mark.parametrize(
    "conv",
    [
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.THIRTY_E_360_ISDA,
    ],
)
@pytest.mark.parametrize(
    "d1,d2",
    [
        (date(2023, 2, 28), date(2023, 3, 31)),
        (date(2024, 2, 29), date(2025, 2, 28)),
        (date(2023, 7, 15), date(2024, 7, 15)),
        (date(2024, 1, 31), date(2024, 8, 31)),
    ],
)
def test_daycount_matches_quantlib_oracle(conv: DayCountConvention, d1: date, d2: date):
    ql_dc = _to_ql_dc(conv)
    ql_val = ql_dc.yearFraction(_to_ql_date(d1), _to_ql_date(d2))
    our_val = year_fraction(d1, d2, conv, is_maturity=False)
    assert our_val == pytest.approx(ql_val, abs=1e-12)


@pytest.mark.parametrize(
    "conv,freq,cpn,ytm,issue,maturity,settle",
    [
        (
            DayCountConvention.ACT_ACT_ICMA,
            Frequency.SEMIANNUAL,
            0.055,
            0.0625,
            date(2023, 5, 15),
            date(2028, 5, 15),
            date(2025, 8, 12),
        ),
        (
            DayCountConvention.THIRTY_360_US,
            Frequency.SEMIANNUAL,
            0.0675,
            0.0510,
            date(2022, 11, 30),
            date(2029, 11, 30),
            date(2025, 6, 16),
        ),
        (
            DayCountConvention.THIRTY_E_360,
            Frequency.ANNUAL,
            0.0425,
            0.0480,
            date(2022, 3, 31),
            date(2027, 3, 31),
            date(2025, 6, 16),
        ),
        (
            DayCountConvention.ACT_365F,
            Frequency.QUARTERLY,
            0.0720,
            0.0840,
            date(2023, 9, 1),
            date(2028, 9, 1),
            date(2025, 6, 16),
        ),
        (
            DayCountConvention.ACT_ACT_ISDA,
            Frequency.SEMIANNUAL,
            0.0625,
            -0.0050,
            date(2023, 3, 15),
            date(2028, 3, 15),
            date(2025, 6, 16),
        ),
    ],
)
def test_bond_pricing_ytm_duration_convexity_matches_quantlib(
    conv: DayCountConvention,
    freq: Frequency,
    cpn: float,
    ytm: float,
    issue: date,
    maturity: date,
    settle: date,
):
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle

    ql_freq = {
        Frequency.ANNUAL: ql.Annual,
        Frequency.SEMIANNUAL: ql.Semiannual,
        Frequency.QUARTERLY: ql.Quarterly,
    }[freq]
    ql_dc = _to_ql_dc(conv)
    ql_cal = ql.NullCalendar()
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(ql_freq),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [cpn], ql_dc)
    ir = ql.InterestRate(ytm, ql_dc, ql.Compounded, ql_freq)

    ql_clean = ql.BondFunctions.cleanPrice(ql_bond, ir, ql_settle)
    ql_acc = ql_bond.accruedAmount(ql_settle)
    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_mod_dur = ql.BondFunctions.duration(ql_bond, ir, ql.Duration.Modified, ql_settle)
    ql_mac_dur = ql.BondFunctions.duration(ql_bond, ir, ql.Duration.Macaulay, ql_settle)
    ql_conv = ql.BondFunctions.convexity(ql_bond, ir, ql_settle)
    ql_ytm = ql.BondFunctions.bondYield(
        ql_bond, ql.BondPrice(ql_clean, ql.BondPrice.Clean), ql_dc, ql.Compounded, ql_freq, ql_settle
    )

    spec = BondSpec(
        bond_id="QL-ORACLE",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=cpn,
        face_value=100.0,
        frequency=freq,
        day_count=conv,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
    )
    res = price_bond(spec, settle, ytm=ytm)
    solved_y = yield_from_price(spec, settle, ql_clean, is_clean=True)

    assert res.accrued_interest == pytest.approx(ql_acc, abs=1e-8)
    assert res.clean_price == pytest.approx(ql_clean, abs=1e-8)
    assert res.dirty_price == pytest.approx(ql_dirty, abs=1e-8)


def test_weekend_payment_lag_and_long_front_stub_match_quantlib():
    # 1. Weekend + holiday payment lag: 2025-02-15 (Sat) -> 2025-02-18 (Tue after Presidents' Day)
    settle_lag = date(2025, 2, 16)
    ql_settle = _to_ql_date(settle_lag)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_cal = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    ql_dc = ql.ActualActual(ql.ActualActual.ISMA)
    sched = ql.Schedule(
        _to_ql_date(date(2024, 8, 15)),
        _to_ql_date(date(2027, 8, 15)),
        ql.Period(ql.Semiannual),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, sched, [0.06], ql_dc, ql.Following)
    ir = ql.InterestRate(0.055, ql_dc, ql.Compounded, ql.Semiannual)

    spec_lag = BondSpec(
        bond_id="LAG-TEST",
        issue_date=date(2024, 8, 15),
        maturity_date=date(2027, 8, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        calendar="USNY",
    )
    res_lag = price_bond(spec_lag, settle_lag, ytm=0.055)
    assert res_lag.accrued_interest == pytest.approx(ql_bond.accruedAmount(ql_settle), abs=1e-8)
    assert res_lag.clean_price == pytest.approx(
        ql.BondFunctions.cleanPrice(ql_bond, ir, ql_settle), abs=1e-8
    )

    # 2. Long front stub under ACT/ACT ICMA
    from bond_engine.types import StubType

    settle_lf = date(2024, 12, 15)
    ql_settle_lf = _to_ql_date(settle_lf)
    ql.Settings.instance().evaluationDate = ql_settle_lf
    sched_lf = ql.Schedule(
        _to_ql_date(date(2024, 9, 1)),
        _to_ql_date(date(2028, 9, 15)),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
        _to_ql_date(date(2025, 3, 15)),
    )
    ql_bond_lf = ql.FixedRateBond(0, 100.0, sched_lf, [0.06], ql_dc)
    ir_lf = ql.InterestRate(0.055, ql_dc, ql.Compounded, ql.Semiannual)
    spec_lf = BondSpec(
        bond_id="LF-TEST",
        issue_date=date(2024, 9, 1),
        maturity_date=date(2028, 9, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
        stub_type=StubType.LONG_FRONT,
    )
    res_lf = price_bond(spec_lf, settle_lf, ytm=0.055)
    assert res_lf.accrued_interest == pytest.approx(ql_bond_lf.accruedAmount(ql_settle_lf), abs=1e-8)
    assert res_lf.clean_price == pytest.approx(
        ql.BondFunctions.cleanPrice(ql_bond_lf, ir_lf, ql_settle_lf), abs=1e-8
    )

    assert res.modified_duration == pytest.approx(ql_mod_dur, abs=1e-6)
    assert res.macaulay_duration == pytest.approx(ql_mac_dur, abs=1e-6)
    assert res.convexity == pytest.approx(ql_conv, abs=1e-5)
    assert solved_y == pytest.approx(ql_ytm, abs=1e-9)


@pytest.mark.parametrize(
    "issue,first_cpn,maturity,settle,stub_rule,conv",
    [
        # Short front stub with ACT/ACT ICMA
        (
            date(2024, 11, 10),
            date(2025, 3, 15),
            date(2029, 9, 15),
            date(2024, 12, 20),
            ql.DateGeneration.Backward,
            DayCountConvention.ACT_ACT_ICMA,
        ),
        # Short back stub with ACT/ACT ICMA
        (
            date(2024, 1, 15),
            date(2024, 7, 15),
            date(2028, 10, 1),
            date(2025, 6, 16),
            ql.DateGeneration.Forward,
            DayCountConvention.ACT_ACT_ICMA,
        ),
    ],
)
def test_irregular_stub_matches_quantlib_oracle(
    issue: date,
    first_cpn: date,
    maturity: date,
    settle: date,
    stub_rule,
    conv: DayCountConvention,
):
    from bond_engine.types import StubType

    _ = first_cpn
    ql_settle = _to_ql_date(settle)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_dc = _to_ql_dc(conv)
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        stub_rule,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [0.0625], ql_dc)
    ytm = 0.058
    ir = ql.InterestRate(ytm, ql_dc, ql.Compounded, ql.Semiannual)

    ql_acc = ql_bond.accruedAmount(ql_settle)
    ql_clean = ql.BondFunctions.cleanPrice(ql_bond, ir, ql_settle)
    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql.Semiannual, ql_settle)

    stub_type = (
        StubType.SHORT_FRONT
        if stub_rule == ql.DateGeneration.Backward
        else StubType.SHORT_BACK
    )
    spec = BondSpec(
        bond_id="QL-STUB",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=0.0625,
        face_value=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=conv,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
        stub_type=stub_type,
    )
    res = price_bond(spec, settle, ytm=ytm)
    assert res.accrued_interest == pytest.approx(ql_acc, abs=1e-8)
    assert res.clean_price == pytest.approx(ql_clean, abs=1e-8)
    assert res.dirty_price == pytest.approx(ql_dirty, abs=1e-8)


def test_weekend_payment_lag_and_long_front_stub_match_quantlib():
    # 1. Weekend + holiday payment lag: 2025-02-15 (Sat) -> 2025-02-18 (Tue after Presidents' Day)
    settle_lag = date(2025, 2, 16)
    ql_settle = _to_ql_date(settle_lag)
    ql.Settings.instance().evaluationDate = ql_settle
    ql_cal = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    ql_dc = ql.ActualActual(ql.ActualActual.ISMA)
    sched = ql.Schedule(
        _to_ql_date(date(2024, 8, 15)),
        _to_ql_date(date(2027, 8, 15)),
        ql.Period(ql.Semiannual),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, sched, [0.06], ql_dc, ql.Following)
    ir = ql.InterestRate(0.055, ql_dc, ql.Compounded, ql.Semiannual)

    spec_lag = BondSpec(
        bond_id="LAG-TEST",
        issue_date=date(2024, 8, 15),
        maturity_date=date(2027, 8, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        calendar="USNY",
    )
    res_lag = price_bond(spec_lag, settle_lag, ytm=0.055)
    assert res_lag.accrued_interest == pytest.approx(ql_bond.accruedAmount(ql_settle), abs=1e-8)
    assert res_lag.clean_price == pytest.approx(
        ql.BondFunctions.cleanPrice(ql_bond, ir, ql_settle), abs=1e-8
    )

    # 2. Long front stub under ACT/ACT ICMA
    from bond_engine.types import StubType

    settle_lf = date(2024, 12, 15)
    ql_settle_lf = _to_ql_date(settle_lf)
    ql.Settings.instance().evaluationDate = ql_settle_lf
    sched_lf = ql.Schedule(
        _to_ql_date(date(2024, 9, 1)),
        _to_ql_date(date(2028, 9, 15)),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
        _to_ql_date(date(2025, 3, 15)),
    )
    ql_bond_lf = ql.FixedRateBond(0, 100.0, sched_lf, [0.06], ql_dc)
    ir_lf = ql.InterestRate(0.055, ql_dc, ql.Compounded, ql.Semiannual)
    spec_lf = BondSpec(
        bond_id="LF-TEST",
        issue_date=date(2024, 9, 1),
        maturity_date=date(2028, 9, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
        stub_type=StubType.LONG_FRONT,
    )
    res_lf = price_bond(spec_lf, settle_lf, ytm=0.055)
    assert res_lf.accrued_interest == pytest.approx(ql_bond_lf.accruedAmount(ql_settle_lf), abs=1e-8)
    assert res_lf.clean_price == pytest.approx(
        ql.BondFunctions.cleanPrice(ql_bond_lf, ir_lf, ql_settle_lf), abs=1e-8
    )


