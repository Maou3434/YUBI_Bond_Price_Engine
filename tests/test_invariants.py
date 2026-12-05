"""Hypothesis property-based tests verifying all 7 mandatory system invariants."""

from datetime import date, timedelta

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.batch import pack_bond_batch, price_batch_jit, solve_ytm_batch_jit
from bond_engine.daycount import year_fraction
from bond_engine.elasticity import OrderBookDemand, clear_primary_issuance
from bond_engine.pricing import price_from_yield, risk_metrics, yield_from_price
from bond_engine.schedule import generate_cash_flows
from bond_engine.types import (
    BidOrder,
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)


@st.composite
def valid_bond_and_state(draw):
    issue_offset = draw(st.integers(min_value=0, max_value=365))
    issue = date(2022, 1, 1) + timedelta(days=issue_offset)
    tenor_years = draw(st.integers(min_value=2, max_value=25))
    maturity = date(issue.year + tenor_years, issue.month, min(issue.day, 28))
    settle_days = draw(st.integers(min_value=1, max_value=(maturity - issue).days - 30))
    settle = issue + timedelta(days=settle_days)

    bond_type = draw(
        st.sampled_from(
            [
                BondType.FIXED,
                BondType.ZERO_COUPON,
                BondType.AMORTIZING,
                BondType.STEP_UP,
                BondType.FLOATING,
            ]
        )
    )
    cpn = 0.0 if bond_type == BondType.ZERO_COUPON else draw(st.floats(min_value=0.005, max_value=0.12))
    freq = (
        Frequency.ZERO
        if bond_type == BondType.ZERO_COUPON
        else draw(st.sampled_from([Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY]))
    )
    dc = draw(st.sampled_from(list(DayCountConvention)))
    stub = draw(st.sampled_from(list(StubType)))
    ex_div = 0 if bond_type == BondType.ZERO_COUPON else draw(st.sampled_from([0, 5, 7]))
    cal = "WEEKEND_ONLY" if ex_div > 0 else "NONE"
    bdc = BusinessDayConvention.FOLLOWING if ex_div > 0 else BusinessDayConvention.UNADJUSTED

    amort = ()
    if bond_type == BondType.AMORTIZING:
        mid1 = date(issue.year + 1, issue.month, min(issue.day, 28))
        amort = ((mid1, 0.3), (maturity, 0.7))

    step_up = ()
    if bond_type == BondType.STEP_UP:
        step_date = date(issue.year + 1, issue.month, min(issue.day, 28))
        step_up = ((step_date, min(0.15, cpn + 0.02)),)

    spread = 0.015 if bond_type == BondType.FLOATING else 0.0
    floor_rate = 0.02 if bond_type == BondType.FLOATING else None
    cap_rate = 0.12 if bond_type == BondType.FLOATING else None

    ytm = draw(st.floats(min_value=-0.02, max_value=0.25))
    spec = BondSpec(
        bond_id="HYP-BOND",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=cpn,
        frequency=freq,
        day_count=dc,
        business_day_convention=bdc,
        calendar=cal,
        stub_type=stub,
        ex_dividend_days=ex_div,
        bond_type=bond_type,
        amortization_schedule=amort,
        step_up_schedule=step_up,
        spread=spread,
        floor_rate=floor_rate,
        cap_rate=cap_rate,
    )
    return spec, settle, ytm


@settings(max_examples=70, deadline=None)
@given(data=valid_bond_and_state())
def test_invariant_parity_roundtrip_monotonicity_convexity(data):
    spec, settle, ytm = data
    cfs = generate_cash_flows(spec, index_rate=0.05 if spec.bond_type == BondType.FLOATING else None)

    # 1. Clean/Dirty Parity
    dirty, clean, acc = price_from_yield(spec, settle, ytm, cash_flows=cfs)
    assert abs(dirty - (clean + acc)) < 1e-11

    # 2. Price <-> YTM Round-Trip (< 1e-10)
    solved_ytm = yield_from_price(spec, settle, clean, is_clean=True, cash_flows=cfs)
    dirty_rt, clean_rt, _ = price_from_yield(spec, settle, solved_ytm, cash_flows=cfs)
    assert abs(clean_rt - clean) < 1e-10
    assert abs(dirty_rt - dirty) < 1e-10

    # 3. Strict Monotonicity (dP/dy < 0) & Positive Convexity (d2P/dy2 > 0)
    dy = 0.0025
    dirty_up, _, _ = price_from_yield(spec, settle, ytm + dy, cash_flows=cfs)
    dirty_dn, _, _ = price_from_yield(spec, settle, ytm - dy, cash_flows=cfs)
    assert dirty_dn > dirty > dirty_up
    metrics = risk_metrics(spec, settle, ytm, cash_flows=cfs)
    assert metrics["convexity"] > 0.0


@settings(max_examples=30, deadline=None)
@given(
    d1=st.dates(min_value=date(2020, 1, 1), max_value=date(2030, 12, 31)),
    span1=st.integers(min_value=0, max_value=400),
    span2=st.integers(min_value=0, max_value=400),
    conv=st.sampled_from(
        [DayCountConvention.ACT_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ISDA]
    ),
)
def test_invariant_daycount_additivity_and_nonnegativity(d1, span1, span2, conv):
    d2 = d1 + timedelta(days=span1)
    d3 = d2 + timedelta(days=span2)
    f12 = year_fraction(d1, d2, conv)
    f23 = year_fraction(d2, d3, conv)
    f13 = year_fraction(d1, d3, conv)
    assert f12 >= 0.0 and f23 >= 0.0
    assert abs((f12 + f23) - f13) < 1e-12


@settings(max_examples=25, deadline=None)
@given(
    prices=st.lists(st.floats(min_value=80.0, max_value=120.0), min_size=4, max_size=12),
    qtys=st.lists(st.floats(min_value=10.0, max_value=200.0), min_size=4, max_size=12),
    supply=st.floats(min_value=50.0, max_value=1000.0),
)
def test_invariant_elasticity_and_clearing_conservation(prices, qtys, supply):
    n = min(len(prices), len(qtys))
    bids = [
        BidOrder(f"INV-{i}", round(prices[i], 4), round(qtys[i], 4))
        for i in range(n)
    ]
    book = OrderBookDemand(bids)
    clr = clear_primary_issuance(bids, supply)
    assert clr.point_elasticity_at_clear <= 0.0
    assert clr.arc_elasticity_band <= 0.0
    assert 0.0 <= clr.total_allocated <= supply + 1e-9
    assert book.point_elasticity(clr.clearing_price) <= 0.0


def test_invariant_serial_vs_parallel_bit_exact_determinism():
    specs = [
        BondSpec(
            bond_id=f"DET-{i}",
            issue_date=date(2022, 1, 15) + timedelta(days=i * 7),
            maturity_date=date(2028 + (i % 6), 1, 15),
            coupon_rate=0.04 + 0.002 * (i % 10),
            frequency=Frequency.SEMIANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
        )
        for i in range(64)
    ]
    settles = [date(2025, 6, 15)] * len(specs)
    pack = pack_bond_batch(specs, settles)
    ytms = np.linspace(-0.005, 0.12, len(specs))

    ser = price_batch_jit(pack, ytms, parallel=False)
    par = price_batch_jit(pack, ytms, parallel=True)
    assert np.array_equal(ser.dirty_prices, par.dirty_prices)
    assert np.array_equal(ser.clean_prices, par.clean_prices)
    assert np.array_equal(ser.convexities, par.convexities)

    ytm_ser = solve_ytm_batch_jit(pack, ser.clean_prices, parallel=False)
    ytm_par = solve_ytm_batch_jit(pack, par.clean_prices, parallel=True)
    assert np.array_equal(ytm_ser, ytm_par)
