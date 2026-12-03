"""Price elasticity of demand, primary-issuance clearing, and supply shock tests."""

from datetime import date

import pytest

from bond_engine.elasticity import (
    IsoElasticDemand,
    LinearDemand,
    OrderBookDemand,
    SemiLogDemand,
    bond_yield_elasticity,
    clear_primary_issuance,
    supply_shock_analysis,
)
from bond_engine.types import BidOrder, BondSpec, DayCountConvention, Frequency


def test_parametric_demand_curves():
    iso = IsoElasticDemand(alpha=1000.0, elasticity=-1.8)
    res_iso = iso.evaluate(100.0)
    assert res_iso.point_elasticity == pytest.approx(-1.8)
    assert res_iso.arc_elasticity < 0.0
    assert res_iso.regime == "elastic"

    lin = LinearDemand(intercept=500.0, slope=3.0)
    res_lin = lin.evaluate(100.0)  # Q=200 -> eps = -3 * 100 / 200 = -1.5
    assert res_lin.quantity_demanded == pytest.approx(200.0)
    assert res_lin.point_elasticity == pytest.approx(-1.5)

    semi = SemiLogDemand(q0=400.0, beta=0.005, p_ref=100.0)
    assert semi.point_elasticity(100.0) == pytest.approx(-0.5)
    assert semi.evaluate(100.0).regime == "inelastic"


def test_primary_issuance_clearing_pro_rata_and_supply_shocks():
    spec = BondSpec(
        bond_id="ISSUE-5Y",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2030, 6, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    bids = [
        BidOrder("INV-A", 101.0, 100.0),
        BidOrder("INV-B", 100.0, 100.0),
        BidOrder("INV-C", 100.0, 100.0),
        BidOrder("INV-D", 99.0, 200.0),
    ]
    # Supply = 200: INV-A gets 100, marginal level 100.0 has 200 demanded vs 100 left -> 50% pro-rata
    clr = clear_primary_issuance(bids, supply=200.0, spec=spec, settlement_date=date(2025, 6, 15))
    assert clr.clearing_price == pytest.approx(100.0)
    assert clr.clearing_yield == pytest.approx(0.06, abs=1e-10)
    assert clr.total_allocated == pytest.approx(200.0)
    assert clr.bid_to_cover == pytest.approx(500.0 / 200.0)
    assert clr.point_elasticity_at_clear <= 0.0

    alloc_map = {inv: qty for inv, _, qty in clr.allocations}
    assert alloc_map["INV-A"] == pytest.approx(100.0)
    assert alloc_map["INV-B"] == pytest.approx(50.0)
    assert alloc_map["INV-C"] == pytest.approx(50.0)
    assert alloc_map["INV-D"] == pytest.approx(0.0)

    shocks = supply_shock_analysis(
        bids, base_supply=200.0, shock_pcts=(-0.5, 0.0, 1.0), spec=spec, settlement_date=date(2025, 6, 15)
    )
    # Increasing supply monotonically lowers or preserves clearing price and raises clearing yield
    assert shocks[0].clearing_price >= shocks[1].clearing_price >= shocks[2].clearing_price
    assert shocks[0].clearing_yield <= shocks[1].clearing_yield <= shocks[2].clearing_yield


def test_bond_yield_elasticity_taylor_accuracy():
    spec = BondSpec(
        bond_id="EL-BOND",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2034, 6, 15),
        coupon_rate=0.055,
        frequency=Frequency.SEMIANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    res = bond_yield_elasticity(spec, date(2025, 6, 15), ytm=0.06, delta_y_bps=25.0)
    assert res["exact_pct_change_up"] < 0.0
    assert res["exact_pct_change_dn"] > 0.0
    # 2nd-order duration+convexity Taylor error for 25bp move should be tiny (< 1e-5)
    assert res["taylor_approximation_error"] < 1e-5
