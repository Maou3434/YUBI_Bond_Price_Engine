"""Deterministic yield-curve interpolation and par-curve bootstrapping."""

from __future__ import annotations

import math
from datetime import date

from bond_engine.types import Compounding, YieldCurveNode


class YieldCurve:
    """Zero/discount yield curve using log-linear discount-factor interpolation.

    Log-linear interpolation on DF(t) is equivalent to piecewise-constant instantaneous
    forward rates, ensuring strictly positive discount factors and monotone time decay
    under positive forward rates.
    """

    def __init__(self, valuation_date: date, nodes: list[YieldCurveNode]) -> None:
        if not nodes:
            raise ValueError("YieldCurve requires at least one node.")
        sorted_nodes = sorted(nodes, key=lambda n: n.tenor_years)
        if sorted_nodes[0].tenor_years > 0.0:
            sorted_nodes.insert(0, YieldCurveNode(tenor_years=0.0, discount_factor=1.0))
        for n in sorted_nodes:
            if n.tenor_years < 0.0 or n.discount_factor <= 0.0:
                raise ValueError(f"Invalid YieldCurveNode: {n}")
        self.valuation_date = valuation_date
        self.nodes = tuple(sorted_nodes)
        self._tenors = [n.tenor_years for n in sorted_nodes]
        self._log_dfs = [math.log(n.discount_factor) for n in sorted_nodes]

    def discount_factor(self, t: float) -> float:
        """Compute deterministic discount factor DF(t) for tenor t >= 0 in years."""
        if t <= 0.0:
            return 1.0
        tenors = self._tenors
        log_dfs = self._log_dfs
        if t >= tenors[-1]:
            if len(tenors) == 1:
                return math.exp(log_dfs[-1])
            # Flat forward extrapolation beyond the longest tenor
            slope = (log_dfs[-1] - log_dfs[-2]) / (tenors[-1] - tenors[-2])
            return math.exp(log_dfs[-1] + slope * (t - tenors[-1]))

        # Binary search for bracketing segment
        lo, hi = 0, len(tenors) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if tenors[mid] <= t:
                lo = mid
            else:
                hi = mid
        t0, t1 = tenors[lo], tenors[hi]
        w = (t - t0) / (t1 - t0)
        return math.exp(log_dfs[lo] + w * (log_dfs[hi] - log_dfs[lo]))

    def zero_rate(
        self, t: float, compounding: Compounding = Compounding.CONTINUOUS, frequency: int = 2
    ) -> float:
        """Convert DF(t) into a zero-coupon rate under the requested compounding convention."""
        if t <= 0.0:
            return 0.0
        df = self.discount_factor(t)
        if compounding == Compounding.CONTINUOUS:
            return -math.log(df) / t
        if compounding == Compounding.SIMPLE:
            return (1.0 / df - 1.0) / t
        return frequency * (df ** (-1.0 / (frequency * t)) - 1.0)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate over [t1, t2]."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1.")
        return (math.log(self.discount_factor(t1)) - math.log(self.discount_factor(t2))) / (t2 - t1)

    @classmethod
    def bootstrap_from_par_curve(
        cls,
        valuation_date: date,
        par_quotes: list[tuple[float, float]],
        frequency: int = 2,
    ) -> YieldCurve:
        """Bootstrap discount factors deterministically from par yield quotes.

        Supports short-end tenors <= 1/frequency as simple money-market yields and
        coupon-bearing par bonds at integer multiples (or interpolated intermediate coupons).
        """
        if not par_quotes:
            raise ValueError("par_quotes cannot be empty.")
        quotes = sorted(par_quotes, key=lambda x: x[0])
        step = 1.0 / frequency

        nodes: list[YieldCurveNode] = [YieldCurveNode(0.0, 1.0)]
        # Maintain running curve for intermediate coupon discounting
        for tenor, par_rate in quotes:
            if tenor <= 0.0:
                raise ValueError(f"Tenor must be positive, got {tenor}.")
            if tenor <= step + 1e-9:
                df = 1.0 / (1.0 + par_rate * tenor)
                nodes.append(YieldCurveNode(tenor, df))
                continue

            temp_curve = cls(valuation_date, nodes)
            # Generate coupon times stepping backward from tenor by 1/frequency
            coupon_times: list[float] = []
            t = tenor
            while t > 1e-9:
                coupon_times.append(t)
                t -= step
            coupon_times.reverse()

            # Par bond equation: 1 = sum_{i < N} (c/freq)*DF(t_i) + (1 + c/freq)*DF(T)
            pv_prior = 0.0
            for prev_t in coupon_times[:-1]:
                # Exact spacing for first stub if tenor is not an exact multiple of step
                dt = step if prev_t >= step - 1e-9 else prev_t
                pv_prior += (par_rate * dt) * temp_curve.discount_factor(prev_t)
            last_dt = coupon_times[-1] - coupon_times[-2] if len(coupon_times) >= 2 else tenor
            df_t = (1.0 - pv_prior) / (1.0 + par_rate * last_dt)
            if df_t <= 0.0:
                raise ValueError(f"Non-positive bootstrapped discount factor at tenor {tenor}.")
            nodes.append(YieldCurveNode(tenor, df_t))

        return cls(valuation_date, nodes)
