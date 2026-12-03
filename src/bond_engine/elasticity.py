"""Price elasticity of demand modeling, primary-issuance clearing, and shock analysis."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import date

from bond_engine.pricing import price_from_yield, yield_from_price
from bond_engine.types import BidOrder, BondSpec, ClearingResult, ElasticityResult


def classify_elasticity(elasticity: float) -> str:
    """Classify demand regime from signed price elasticity of demand."""
    mag = abs(elasticity)
    if math.isclose(mag, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        return "unit_elastic"
    return "elastic" if mag > 1.0 else "inelastic"


def bond_yield_elasticity(
    spec: BondSpec,
    settlement_date: date,
    ytm: float,
    delta_y_bps: float = 25.0,
) -> dict[str, float]:
    """Compare exact price sensitivity against duration-convexity Taylor approximation."""
    dy = delta_y_bps * 1e-4
    p0, _, _ = price_from_yield(spec, settlement_date, ytm)
    p_up, _, _ = price_from_yield(spec, settlement_date, ytm + dy)
    p_dn, _, _ = price_from_yield(spec, settlement_date, ytm - dy)

    pct_change_up = (p_up - p0) / p0
    pct_change_dn = (p_dn - p0) / p0
    # Yield elasticity of bond price: (% change in P) / (% change in (1 + y))
    mod_dur_approx = (p_dn - p_up) / (2.0 * p0 * dy)
    convexity_approx = (p_up + p_dn - 2.0 * p0) / (p0 * dy * dy)
    taylor_up = -mod_dur_approx * dy + 0.5 * convexity_approx * (dy * dy)

    return {
        "base_dirty_price": p0,
        "delta_y_bps": delta_y_bps,
        "exact_pct_change_up": pct_change_up,
        "exact_pct_change_dn": pct_change_dn,
        "taylor_pct_change_up": taylor_up,
        "taylor_approximation_error": abs(pct_change_up - taylor_up),
        "yield_semi_elasticity": -mod_dur_approx,
    }


class DemandCurve(ABC):
    """Abstract downward-sloping investor demand curve Q(P)."""

    @abstractmethod
    def quantity(self, price: float) -> float:
        """Quantity demanded at price P > 0."""

    @abstractmethod
    def point_elasticity(self, price: float) -> float:
        """Point price elasticity of demand: (dQ/dP) * (P/Q)."""

    def arc_elasticity(self, p1: float, p2: float) -> float:
        """Midpoint (arc) elasticity between p1 and p2."""
        if p1 <= 0.0 or p2 <= 0.0 or p1 == p2:
            raise ValueError("Arc elasticity requires two distinct positive prices.")
        q1 = self.quantity(p1)
        q2 = self.quantity(p2)
        q_avg = 0.5 * (q1 + q2)
        p_avg = 0.5 * (p1 + p2)
        if q_avg == 0.0:
            return 0.0
        return ((q2 - q1) / q_avg) / ((p2 - p1) / p_avg)

    def evaluate(self, price: float, band_pct: float = 0.01) -> ElasticityResult:
        """Evaluate demand quantity, point elasticity, and local arc elasticity."""
        q = self.quantity(price)
        pe = self.point_elasticity(price)
        ae = self.arc_elasticity(price * (1.0 - band_pct), price * (1.0 + band_pct))
        return ElasticityResult(
            reference_price=price,
            quantity_demanded=q,
            point_elasticity=pe,
            arc_elasticity=ae,
            regime=classify_elasticity(pe),
        )


class IsoElasticDemand(DemandCurve):
    """Constant-elasticity demand curve Q(P) = alpha * P^epsilon (epsilon <= 0)."""

    def __init__(self, alpha: float, elasticity: float) -> None:
        if alpha <= 0.0:
            raise ValueError("alpha must be positive.")
        if elasticity > 0.0:
            raise ValueError("Downward-sloping demand requires elasticity <= 0.")
        self.alpha = alpha
        self.elasticity = elasticity

    def quantity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return self.alpha * (price ** self.elasticity)

    def point_elasticity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return self.elasticity


class LinearDemand(DemandCurve):
    """Linear demand Q(P) = max(0, intercept - slope * P) with slope >= 0."""

    def __init__(self, intercept: float, slope: float) -> None:
        if intercept <= 0.0 or slope < 0.0:
            raise ValueError("LinearDemand requires intercept > 0 and slope >= 0.")
        self.intercept = intercept
        self.slope = slope

    def quantity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return max(0.0, self.intercept - self.slope * price)

    def point_elasticity(self, price: float) -> float:
        q = self.quantity(price)
        if q <= 0.0:
            return 0.0
        return -self.slope * (price / q)


class SemiLogDemand(DemandCurve):
    """Exponential/semi-log demand Q(P) = q0 * exp(-beta * (P - p_ref)), beta >= 0."""

    def __init__(self, q0: float, beta: float, p_ref: float = 100.0) -> None:
        if q0 <= 0.0 or beta < 0.0:
            raise ValueError("SemiLogDemand requires q0 > 0 and beta >= 0.")
        self.q0 = q0
        self.beta = beta
        self.p_ref = p_ref

    def quantity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return self.q0 * math.exp(-self.beta * (price - self.p_ref))

    def point_elasticity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return -self.beta * price


class OrderBookDemand(DemandCurve):
    """Empirical investor limit-order demand ladder with smoothed elasticity estimation."""

    def __init__(self, bids: list[BidOrder] | tuple[BidOrder, ...]) -> None:
        if not bids:
            raise ValueError("OrderBookDemand requires at least one bid.")
        for b in bids:
            if b.limit_price <= 0.0 or b.quantity < 0.0:
                raise ValueError(f"Invalid bid order: {b}")
        # Aggregate by distinct limit price sorted descending (highest willingness to pay first)
        grouped: dict[float, float] = {}
        for b in bids:
            grouped[b.limit_price] = grouped.get(b.limit_price, 0.0) + b.quantity
        desc_prices = sorted(grouped.keys(), reverse=True)

        cum = 0.0
        levels: list[tuple[float, float]] = []
        for p in desc_prices:
            cum += grouped[p]
            levels.append((p, cum))
        # Store ascending by price for interpolation: (price, cumulative_demand_at_or_above_price)
        self._asc_levels = list(reversed(levels))
        self.bids = tuple(bids)

    def quantity(self, price: float) -> float:
        """Exact step-wise cumulative quantity demanded at limit_price >= price."""
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        return sum(b.quantity for b in self.bids if b.limit_price >= price)

    def smoothed_quantity(self, price: float) -> float:
        """Piecewise-linear envelope over bid levels for continuous local elasticity."""
        if price <= 0.0:
            raise ValueError("Price must be positive.")
        levels = self._asc_levels
        if price <= levels[0][0]:
            return levels[0][1]
        if price > levels[-1][0]:
            return 0.0
        for i in range(len(levels) - 1):
            p_lo, q_lo = levels[i]
            p_hi, q_hi = levels[i + 1]
            if p_lo <= price <= p_hi:
                if p_hi == p_lo:
                    return q_hi
                w = (price - p_lo) / (p_hi - p_lo)
                return q_lo + w * (q_hi - q_lo)
        return 0.0

    def point_elasticity(self, price: float) -> float:
        """Local smoothed price elasticity (dQ/dP)*(P/Q) <= 0."""
        levels = self._asc_levels
        q = self.smoothed_quantity(price)
        if q <= 0.0 or len(levels) < 2:
            return 0.0
        if price <= levels[0][0]:
            p0, q0 = levels[0]
            p1, q1 = levels[1]
            slope = (q1 - q0) / (p1 - p0) if p1 != p0 else 0.0
            return min(0.0, slope * (price / q))
        if price >= levels[-1][0]:
            p0, q0 = levels[-2]
            p1, q1 = levels[-1]
            slope = (q1 - q0) / (p1 - p0) if p1 != p0 else 0.0
            return min(0.0, slope * (price / q))
        for i in range(len(levels) - 1):
            p0, q0 = levels[i]
            p1, q1 = levels[i + 1]
            if p0 <= price <= p1:
                slope = (q1 - q0) / (p1 - p0) if p1 != p0 else 0.0
                return min(0.0, slope * (price / q))
        return 0.0

    def arc_elasticity(self, p1: float, p2: float) -> float:
        if p1 <= 0.0 or p2 <= 0.0 or p1 == p2:
            raise ValueError("Arc elasticity requires two distinct positive prices.")
        q1 = self.smoothed_quantity(p1)
        q2 = self.smoothed_quantity(p2)
        q_avg = 0.5 * (q1 + q2)
        p_avg = 0.5 * (p1 + p2)
        if q_avg == 0.0:
            return 0.0
        return min(0.0, ((q2 - q1) / q_avg) / ((p2 - p1) / p_avg))


def clear_primary_issuance(
    bids: list[BidOrder] | tuple[BidOrder, ...],
    supply: float,
    spec: BondSpec | None = None,
    settlement_date: date | None = None,
) -> ClearingResult:
    """Clear a uniform-price bond auction with deterministic pro-rata marginal tie-breaking."""
    if supply <= 0.0:
        raise ValueError("Issuance supply must be positive.")
    book = OrderBookDemand(bids)
    total_demand = sum(b.quantity for b in book.bids)

    # Sort descending by limit_price, then deterministically by investor_id
    ordered = sorted(book.bids, key=lambda b: (-b.limit_price, b.investor_id))

    # Group by price level to apply pro-rata rationing fairly at the marginal clearing level
    grouped_levels: list[tuple[float, list[BidOrder]]] = []
    for bid in ordered:
        if grouped_levels and grouped_levels[-1][0] == bid.limit_price:
            grouped_levels[-1][1].append(bid)
        else:
            grouped_levels.append((bid.limit_price, [bid]))

    remaining = supply
    clearing_price = ordered[-1].limit_price
    allocations: list[tuple[str, float, float]] = []

    for level_price, level_bids in grouped_levels:
        level_qty = sum(b.quantity for b in level_bids)
        if remaining <= 1e-12:
            for b in level_bids:
                allocations.append((b.investor_id, b.limit_price, 0.0))
            continue

        clearing_price = level_price
        if level_qty <= remaining + 1e-12:
            fill_ratio = 1.0
            allocated_here = min(remaining, level_qty)
            remaining = max(0.0, remaining - allocated_here)
        else:
            fill_ratio = remaining / level_qty
            remaining = 0.0

        for b in level_bids:
            allocations.append((b.investor_id, b.limit_price, b.quantity * fill_ratio))

    total_allocated = sum(a[2] for a in allocations)
    bid_to_cover = total_demand / supply

    # Clearing yield (when bond term sheet & settlement date are provided)
    clearing_yield: float | None = None
    if spec is not None and settlement_date is not None:
        clearing_yield = yield_from_price(spec, settlement_date, clearing_price, is_clean=True)

    # Proceeds based on uniform clearing price (scaled per 100 par if face_value == 100)
    par_scale = (spec.face_value if spec is not None else 100.0)
    issuer_proceeds = total_allocated * (clearing_price / par_scale)

    point_el = book.point_elasticity(clearing_price)
    band_lo = max(1e-4, clearing_price * 0.99)
    band_hi = clearing_price * 1.01
    arc_el = book.arc_elasticity(band_lo, band_hi)

    return ClearingResult(
        supply=supply,
        clearing_price=clearing_price,
        clearing_yield=clearing_yield,
        total_demand=total_demand,
        total_allocated=total_allocated,
        bid_to_cover=bid_to_cover,
        issuer_proceeds=issuer_proceeds,
        point_elasticity_at_clear=point_el,
        arc_elasticity_band=arc_el,
        allocations=tuple(allocations),
    )


def supply_shock_analysis(
    bids: list[BidOrder] | tuple[BidOrder, ...],
    base_supply: float,
    shock_pcts: tuple[float, ...] = (-0.20, -0.10, 0.0, 0.10, 0.25),
    spec: BondSpec | None = None,
    settlement_date: date | None = None,
) -> list[ClearingResult]:
    """Evaluate primary-issuance clearing price/yield sensitivity across supply shocks."""
    results: list[ClearingResult] = []
    for pct in shock_pcts:
        shocked_supply = base_supply * (1.0 + pct)
        if shocked_supply <= 0.0:
            raise ValueError(f"Shock {pct} yields non-positive supply.")
        results.append(clear_primary_issuance(bids, shocked_supply, spec=spec, settlement_date=settlement_date))
    return results
