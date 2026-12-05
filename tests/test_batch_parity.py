"""Stress parity tests comparing batch Numba/Python kernels vs scalar reference solvers."""

from datetime import date

import numpy as np
import pytest

from bond_engine.batch import (
    _price_batch_python_baseline,
    pack_bond_batch,
    price_batch_jit,
    solve_ytm_batch_jit,
)
from bond_engine.pricing import price_from_yield, risk_metrics, yield_from_price
from bond_engine.types import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


def _stress_universe() -> tuple[list[BondSpec], list[date], np.ndarray, list[float]]:
    """Construct diverse stress scenarios: discount, premium, near-zero, short-mat, neg-yield, ex-div."""
    cases: list[tuple[BondSpec, date, float | None, float | None]] = [
        # 1. Deep discount (target price = 20.0)
        (
            BondSpec(
                bond_id="DEEP-DISCOUNT",
                issue_date=date(2022, 1, 15),
                maturity_date=date(2030, 1, 15),
                coupon_rate=0.03,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.THIRTY_360_US,
            ),
            date(2025, 6, 15),
            None,
            20.0,
        ),
        # 2. Deep premium (target price = 180.0)
        (
            BondSpec(
                bond_id="DEEP-PREMIUM",
                issue_date=date(2022, 1, 15),
                maturity_date=date(2030, 1, 15),
                coupon_rate=0.09,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
            ),
            date(2025, 6, 15),
            None,
            180.0,
        ),
        # 3. Extreme negative yield (-5%, -25%, -80%)
        (
            BondSpec(
                bond_id="NEG-5PCT",
                issue_date=date(2022, 6, 15),
                maturity_date=date(2027, 6, 15),
                coupon_rate=0.01,
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 15),
            -0.05,
            None,
        ),
        (
            BondSpec(
                bond_id="NEG-25PCT",
                issue_date=date(2022, 6, 15),
                maturity_date=date(2027, 6, 15),
                coupon_rate=0.01,
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 15),
            -0.25,
            None,
        ),
        (
            BondSpec(
                bond_id="NEG-80PCT",
                issue_date=date(2023, 6, 15),
                maturity_date=date(2027, 6, 15),
                coupon_rate=0.01,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 15),
            -0.80,
            None,
        ),
        # 4. Prices close to zero (0.50 and 0.05)
        (
            BondSpec(
                bond_id="NEAR-ZERO-050",
                issue_date=date(2022, 6, 15),
                maturity_date=date(2032, 6, 15),
                coupon_rate=0.05,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 15),
            None,
            0.50,
        ),
        (
            BondSpec(
                bond_id="NEAR-ZERO-005",
                issue_date=date(2022, 6, 15),
                maturity_date=date(2032, 6, 15),
                coupon_rate=0.05,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 15),
            None,
            0.05,
        ),
        # 5. Very short maturities (1 day, 3 days, 14 days to maturity)
        (
            BondSpec(
                bond_id="SHORT-1D",
                issue_date=date(2024, 6, 15),
                maturity_date=date(2025, 6, 15),
                coupon_rate=0.06,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 14),
            0.045,
            None,
        ),
        (
            BondSpec(
                bond_id="SHORT-3D",
                issue_date=date(2024, 6, 15),
                maturity_date=date(2025, 6, 15),
                coupon_rate=0.06,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 12),
            0.08,
            None,
        ),
        (
            BondSpec(
                bond_id="SHORT-14D",
                issue_date=date(2024, 6, 15),
                maturity_date=date(2025, 6, 15),
                coupon_rate=0.06,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_365F,
            ),
            date(2025, 6, 1),
            -0.02,
            None,
        ),
        # 6. Ex-dividend bond (inside 7-business-day window -> negative accrued)
        (
            BondSpec(
                bond_id="EXDIV-CASE",
                issue_date=date(2023, 1, 15),
                maturity_date=date(2028, 1, 15),
                coupon_rate=0.07,
                frequency=Frequency.SEMIANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
                business_day_convention=BusinessDayConvention.FOLLOWING,
                calendar="WEEKEND_ONLY",
                ex_dividend_days=7,
            ),
            date(2025, 7, 10),
            0.062,
            None,
        ),
        # 7. Zero-coupon distressed bond
        (
            BondSpec(
                bond_id="ZERO-DISTRESSED",
                issue_date=date(2020, 6, 15),
                maturity_date=date(2035, 6, 15),
                coupon_rate=0.0,
                frequency=Frequency.ZERO,
                day_count=DayCountConvention.ACT_365F,
                bond_type=BondType.ZERO_COUPON,
            ),
            date(2025, 6, 15),
            None,
            12.5,
        ),
    ]

    specs: list[BondSpec] = []
    settles: list[date] = []
    scalar_ytms: list[float] = []
    clean_targets: list[float] = []

    for spec, settle, y_in, p_in in cases:
        specs.append(spec)
        settles.append(settle)
        if y_in is not None:
            _, clean, _ = price_from_yield(spec, settle, y_in)
            scalar_ytms.append(y_in)
            clean_targets.append(clean)
        else:
            assert p_in is not None
            y_solved = yield_from_price(spec, settle, p_in, is_clean=True)
            scalar_ytms.append(y_solved)
            clean_targets.append(p_in)

    return specs, settles, np.array(scalar_ytms, dtype=np.float64), clean_targets


def test_python_baseline_and_numba_match_scalar_across_all_6_metrics():
    specs, settles, scalar_ytms, _ = _stress_universe()
    pack = pack_bond_batch(specs, settles)

    py_out = _price_batch_python_baseline(pack, scalar_ytms)
    ser_out = price_batch_jit(pack, scalar_ytms, parallel=False)
    par_out = price_batch_jit(pack, scalar_ytms, parallel=True)

    # Bit-exact parity between serial & parallel Numba across all 6 metrics
    assert np.array_equal(ser_out.dirty_prices, par_out.dirty_prices)
    assert np.array_equal(ser_out.clean_prices, par_out.clean_prices)
    assert np.array_equal(ser_out.macaulay_durations, par_out.macaulay_durations)
    assert np.array_equal(ser_out.modified_durations, par_out.modified_durations)
    assert np.array_equal(ser_out.convexities, par_out.convexities)
    assert np.array_equal(ser_out.dv01s, par_out.dv01s)

    # Apples-to-apples Python baseline matches Numba across all 6 metrics
    assert np.max(np.abs(py_out.dirty_prices - par_out.dirty_prices)) < 1e-12
    assert np.max(np.abs(py_out.clean_prices - par_out.clean_prices)) < 1e-12
    assert np.max(np.abs(py_out.macaulay_durations - par_out.macaulay_durations)) < 1e-12
    assert np.max(np.abs(py_out.modified_durations - par_out.modified_durations)) < 1e-12
    assert np.max(np.abs(py_out.convexities - par_out.convexities)) < 1e-12
    assert np.max(np.abs(py_out.dv01s - par_out.dv01s)) < 1e-12

    # Batch matches scalar reference pricing + risk_metrics
    for i, (spec, settle, ytm) in enumerate(zip(specs, settles, scalar_ytms)):
        s_dirty, s_clean, _ = price_from_yield(spec, settle, float(ytm))
        s_risk = risk_metrics(spec, settle, float(ytm))
        assert par_out.dirty_prices[i] == pytest.approx(s_dirty, abs=1e-11)
        assert par_out.clean_prices[i] == pytest.approx(s_clean, abs=1e-11)
        assert par_out.macaulay_durations[i] == pytest.approx(s_risk["macaulay_duration"], abs=1e-10)
        assert par_out.modified_durations[i] == pytest.approx(s_risk["modified_duration"], abs=1e-10)
        assert par_out.convexities[i] == pytest.approx(s_risk["convexity"], abs=1e-9)
        assert par_out.dv01s[i] == pytest.approx(s_risk["dv01"], abs=1e-11)


def test_batch_ytm_solver_matches_scalar_across_extreme_regimes():
    specs, settles, scalar_ytms, clean_targets = _stress_universe()
    pack = pack_bond_batch(specs, settles)
    cp_arr = np.array(clean_targets, dtype=np.float64)

    batch_ser = solve_ytm_batch_jit(pack, cp_arr, parallel=False)
    batch_par = solve_ytm_batch_jit(pack, cp_arr, parallel=True)

    # Bit-exact serial vs parallel parity on YTM solves across all extreme regimes
    assert np.array_equal(batch_ser, batch_par)

    for i, spec in enumerate(specs):
        assert batch_par[i] == pytest.approx(scalar_ytms[i], abs=1e-9), (
            f"Mismatch for {spec.bond_id}: batch={batch_par[i]} vs scalar={scalar_ytms[i]}"
        )


def test_batch_ytm_solver_rejects_invalid_target_prices():
    spec = BondSpec(
        bond_id="INVALID-PRICE",
        issue_date=date(2023, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        calendar="WEEKEND_ONLY",
        ex_dividend_days=7,
    )
    # Normal settlement (accrued > 0) with negative dirty price (-5.0), zero dirty, and NaN
    settle_norm = date(2025, 6, 15)
    # Ex-div settlement (accrued < 0, ~ -0.10): clean_price = 0.0 -> dirty < 0
    settle_ex = date(2025, 7, 10)
    pack = pack_bond_batch([spec, spec, spec, spec], [settle_norm, settle_norm, settle_norm, settle_ex])

    # Exact accrued at settle_norm makes clean = -accrued -> dirty = 0.0
    zero_dirty_clean = -float(pack.accrued[0])
    bad_prices = np.array([zero_dirty_clean, -5.0, np.nan, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="Invalid or unbracketed target price"):
        solve_ytm_batch_jit(pack, bad_prices, parallel=True, raise_on_invalid=True)

    out_nan = solve_ytm_batch_jit(pack, bad_prices, parallel=True, raise_on_invalid=False)
    assert np.all(np.isnan(out_nan))
