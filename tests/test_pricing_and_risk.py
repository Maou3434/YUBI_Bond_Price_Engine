"""Pricing, accrued, YTM solver, Z-spread, and risk analytics unit & edge-case tests."""

from datetime import date

import pytest

from bond_engine.curve import YieldCurve
from bond_engine.pricing import (
    price_bond,
    price_from_curve,
    price_from_yield,
    risk_metrics,
    solve_z_spread,
    yield_from_price,
)
from bond_engine.types import BondSpec, BondType, DayCountConvention, Frequency


def test_par_bond_identity():
    spec = BondSpec(
        bond_id="PAR-5Y",
        issue_date=date(2024, 5, 15),
        maturity_date=date(2029, 5, 15),
        coupon_rate=0.06,
        face_value=100.0,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    dirty, clean, acc = price_from_yield(spec, date(2025, 5, 15), ytm=0.06)
    assert acc == pytest.approx(0.0, abs=1e-12)
    assert clean == pytest.approx(100.0, abs=1e-10)
    assert dirty == pytest.approx(100.0, abs=1e-10)


@pytest.mark.parametrize("target_ytm", [-0.04, -0.005, 0.0, 0.055, 0.25, 0.80])
def test_ytm_solver_extreme_yields(target_ytm: float):
    spec = BondSpec(
        bond_id="EXTREME-YTM",
        issue_date=date(2023, 3, 15),
        maturity_date=date(2030, 3, 15),
        coupon_rate=0.05,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    settle = date(2025, 6, 15)
    _, clean, _ = price_from_yield(spec, settle, target_ytm)
    solved = yield_from_price(spec, settle, clean, is_clean=True)
    assert solved == pytest.approx(target_ytm, abs=1e-10)


def test_one_day_to_maturity_and_long_zero_coupon():
    short_spec = BondSpec(
        bond_id="1D-MAT",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2025, 6, 15),
        coupon_rate=0.08,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle_1d = date(2025, 6, 14)
    _, clean, _ = price_from_yield(short_spec, settle_1d, 0.05)
    assert yield_from_price(short_spec, settle_1d, clean, is_clean=True) == pytest.approx(
        0.05, abs=1e-9
    )

    zero_spec = BondSpec(
        bond_id="40Y-ZERO",
        issue_date=date(2020, 1, 1),
        maturity_date=date(2060, 1, 1),
        coupon_rate=0.0,
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        bond_type=BondType.ZERO_COUPON,
    )
    _, z_clean, z_acc = price_from_yield(zero_spec, date(2025, 1, 1), 0.065)
    assert z_acc == 0.0
    assert yield_from_price(zero_spec, date(2025, 1, 1), z_clean) == pytest.approx(
        0.065, abs=1e-10
    )


def test_z_spread_round_trip_and_duration_agreement():
    val_date = date(2025, 6, 16)
    curve = YieldCurve.bootstrap_from_par_curve(
        val_date,
        [(0.5, 0.05), (1.0, 0.052), (2.0, 0.055), (5.0, 0.06), (10.0, 0.064)],
        frequency=2,
    )
    spec = BondSpec(
        bond_id="ZSPD-TEST",
        issue_date=date(2023, 6, 16),
        maturity_date=date(2030, 6, 16),
        coupon_rate=0.065,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    _, target_clean, _ = price_from_curve(spec, val_date, curve, z_spread=0.0125)
    solved_z = solve_z_spread(spec, val_date, target_clean, curve)
    assert solved_z == pytest.approx(0.0125, abs=1e-10)

    res = price_bond(spec, val_date, clean_price=target_clean, curve=curve)
    assert res.effective_duration == pytest.approx(res.modified_duration, rel=1e-4)
    assert res.convexity > 0.0
    assert res.dv01 > 0.0
