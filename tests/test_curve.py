"""Yield curve validation, log-linear interpolation, extrapolation, and QuantLib oracle tests.

Oracle scope note:
- Standard aligned/gapped integer-period par curves (Annual, Semiannual, Quarterly)
  under 30/360 BondBasis + NullCalendar are cross-validated directly against
  independently constructed QuantLib DepositRateHelper + FixedRateBondHelper
  instruments via QuantLib.PiecewiseLogLinearDiscount.
- Fractional non-aligned stub tenors (e.g., 0.75Y, 1.25Y, 2.5Y) use our backward
  first-stub par convention and are verified via exact par-repricing self-consistency
  (|PV - 1.0| < 1e-12) rather than independent QuantLib helpers.
"""

from datetime import date

import pytest
import QuantLib as ql

from bond_engine.curve import YieldCurve
from bond_engine.types import Compounding, YieldCurveNode


def _reprice_par_quote(curve: YieldCurve, tenor: float, par_rate: float, frequency: int) -> float:
    step = 1.0 / frequency
    if tenor <= step + 1e-9:
        return (1.0 + par_rate * tenor) * curve.discount_factor(tenor)
    times: list[float] = []
    t = tenor
    while t > 1e-9:
        times.append(t)
        t -= step
    times.reverse()
    dts = [times[0]] + [times[i] - times[i - 1] for i in range(1, len(times))]
    pv = sum((par_rate * dt) * curve.discount_factor(ct) for ct, dt in zip(times, dts))
    pv += curve.discount_factor(tenor)
    return pv


def test_curve_validation_errors():
    val = date(2025, 6, 16)
    with pytest.raises(ValueError, match="empty"):
        YieldCurve.bootstrap_from_par_curve(val, [])

    with pytest.raises(ValueError, match="frequency"):
        YieldCurve.bootstrap_from_par_curve(val, [(1.0, 0.05)], frequency=3)

    with pytest.raises(ValueError, match="Duplicate"):
        YieldCurve.bootstrap_from_par_curve(val, [(1.0, 0.05), (1.0, 0.055)], frequency=2)

    with pytest.raises(ValueError, match="Duplicate"):
        YieldCurve(val, [YieldCurveNode(1.0, 0.95), YieldCurveNode(1.0, 0.94)])

    with pytest.raises(ValueError, match="Discount factor at tenor 0.0"):
        YieldCurve(val, [YieldCurveNode(0.0, 0.99), YieldCurveNode(1.0, 0.95)])

    with pytest.raises(ValueError, match="positive"):
        YieldCurve.bootstrap_from_par_curve(val, [(0.0, 0.05)], frequency=2)

    with pytest.raises(ValueError, match="positive"):
        YieldCurve.bootstrap_from_par_curve(val, [(-1.0, 0.05)], frequency=2)

    for bad_rate in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            YieldCurve.bootstrap_from_par_curve(val, [(1.0, bad_rate)], frequency=2)

    with pytest.raises(ValueError, match="Implausible"):
        YieldCurve.bootstrap_from_par_curve(val, [(0.5, -2.5)], frequency=2)

    with pytest.raises(ValueError, match="Non-positive"):
        YieldCurve.bootstrap_from_par_curve(val, [(0.5, 0.10), (1.0, 2.20)], frequency=2)

    with pytest.raises(ValueError, match="bracket"):
        YieldCurve.bootstrap_from_par_curve(val, [(0.5, 0.10), (2.0, 2.20)], frequency=2)

    c = YieldCurve(val, [YieldCurveNode(1.0, 0.95)])
    with pytest.raises(ValueError, match="finite"):
        c.discount_factor(float("nan"))
    assert c.discount_factor(2.0) == pytest.approx(0.95**2, abs=1e-12)


def test_unsorted_quotes_nonaligned_tenors_and_frequencies():
    val = date(2025, 6, 16)
    # Unsorted quotes with gaps (2Y -> 5Y -> 7Y) and non-aligned tenors (0.75Y, 1.25Y, 2.5Y)
    quotes = [
        (7.0, 0.0628),
        (0.25, 0.0525),
        (2.5, 0.0578),
        (5.0, 0.0610),
        (0.75, 0.0542),
        (1.25, 0.0558),
        (0.5, 0.0535),
        (1.0, 0.0550),
    ]
    for freq in (1, 2, 4, 12):
        curve = YieldCurve.bootstrap_from_par_curve(val, quotes, frequency=freq)
        for tenor, rate in quotes:
            pv = _reprice_par_quote(curve, tenor, rate, freq)
            assert pv == pytest.approx(1.0, abs=1e-12)


def test_positivity_monotonicity_boundaries_and_extrapolation():
    val = date(2025, 6, 16)
    quotes = [(0.5, 0.05), (1.0, 0.054), (2.0, 0.058), (5.0, 0.062)]
    curve = YieldCurve.bootstrap_from_par_curve(val, quotes, frequency=2)

    # Strict positivity and monotonicity across dense grid (0.0 .. 15.0Y)
    grid_t = [k * 0.125 for k in range(121)]
    dfs = [curve.discount_factor(t) for t in grid_t]
    assert all(df > 0.0 for df in dfs)
    assert all(dfs[i] > dfs[i + 1] for i in range(len(dfs) - 1))

    # Continuity around pillar boundaries (t_i +/- 1e-6)
    for node in curve.nodes[1:]:
        df_pillar = curve.discount_factor(node.tenor_years)
        assert df_pillar == pytest.approx(node.discount_factor, abs=1e-14)
        assert abs(curve.discount_factor(node.tenor_years - 1e-6) - df_pillar) < 1e-5
        assert abs(curve.discount_factor(node.tenor_years + 1e-6) - df_pillar) < 1e-5

    # Piecewise-constant forward rate inside segment (2.0, 5.0)
    f_2_3 = curve.forward_rate(2.0, 3.0)
    f_3_4 = curve.forward_rate(3.0, 4.0)
    f_2_5 = curve.forward_rate(2.0, 5.0)
    assert f_2_3 == pytest.approx(f_3_4, abs=1e-12)
    assert f_2_3 == pytest.approx(f_2_5, abs=1e-12)

    # Flat forward extrapolation beyond 5.0Y matches slope on [2.0, 5.0]
    f_5_10 = curve.forward_rate(5.0, 10.0)
    assert f_5_10 == pytest.approx(f_2_5, abs=1e-12)
    assert curve.zero_rate(0.0) == 0.0
    assert curve.discount_factor(0.0) == 1.0


@pytest.mark.parametrize(
    "freq,ql_freq,mm_months,quotes",
    [
        # Semiannual aligned curve
        (
            2,
            ql.Semiannual,
            6,
            [(0.5, 0.0535), (1.0, 0.0550), (2.0, 0.0570), (3.0, 0.0585), (5.0, 0.0610)],
        ),
        # Annual gapped curve (1Y -> 3Y -> 5Y)
        (
            1,
            ql.Annual,
            12,
            [(1.0, 0.0540), (3.0, 0.0585), (5.0, 0.0615)],
        ),
        # Quarterly gapped curve (0.25Y -> 1Y -> 3Y -> 5Y)
        (
            4,
            ql.Quarterly,
            3,
            [(0.25, 0.0525), (1.0, 0.0550), (3.0, 0.0585), (5.0, 0.0610)],
        ),
    ],
)
def test_curve_bootstrap_matches_quantlib_piecewise_loglinear(
    freq: int,
    ql_freq: int,
    mm_months: int,
    quotes: list[tuple[float, float]],
):
    val = date(2025, 6, 16)
    ql_val = ql.Date(16, 6, 2025)
    ql.Settings.instance().evaluationDate = ql_val
    dc = ql.Thirty360(ql.Thirty360.BondBasis)
    cal = ql.NullCalendar()

    helpers = [
        ql.DepositRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(quotes[0][1])),
            ql.Period(mm_months, ql.Months),
            0,
            cal,
            ql.Unadjusted,
            False,
            dc,
        )
    ]
    for tenor_yrs, rate in quotes[1:]:
        mat = ql_val + ql.Period(int(round(tenor_yrs * 12)), ql.Months)
        sched = ql.Schedule(
            ql_val,
            mat,
            ql.Period(ql_freq),
            cal,
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        helpers.append(
            ql.FixedRateBondHelper(
                ql.QuoteHandle(ql.SimpleQuote(100.0)),
                0,
                100.0,
                sched,
                [rate],
                dc,
                ql.Unadjusted,
            )
        )

    ql_curve = ql.PiecewiseLogLinearDiscount(ql_val, helpers, dc)
    our_curve = YieldCurve.bootstrap_from_par_curve(val, quotes, frequency=freq)

    # Compare pillar tenors and interpolated tenors across 0.25Y..5Y
    for t_months in (3, 6, 9, 12, 18, 24, 30, 36, 48, 60):
        if t_months < mm_months:
            continue
        t_yrs = t_months / 12.0
        target_d = ql_val + ql.Period(t_months, ql.Months)
        ql_df = ql_curve.discount(target_d)
        ql_zero = ql_curve.zeroRate(target_d, dc, ql.Continuous).rate()
        assert our_curve.discount_factor(t_yrs) == pytest.approx(ql_df, abs=1e-11)
        assert our_curve.zero_rate(t_yrs, Compounding.CONTINUOUS) == pytest.approx(
            ql_zero, abs=1e-11
        )
