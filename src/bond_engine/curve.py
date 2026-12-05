"""Deterministic yield-curve interpolation and par-curve bootstrapping."""

from __future__ import annotations

import math
from datetime import date

from bond_engine.types import Compounding, YieldCurveNode


def _brent_curve_root(fn, a: float, b: float, tol: float = 1e-14, max_iter: int = 100) -> float:
    """Bracketed Brent solver for monotone discount-factor gap equations."""
    fa = fn(a)
    fb = fn(b)
    if abs(fa) <= tol:
        return a
    if abs(fb) <= tol:
        return b
    if fa * fb > 0.0:
        raise ValueError(f"Bootstrap gap root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c, fc = a, fa
    mflag = True
    d = 0.0
    for _ in range(max_iter):
        if abs(fb) <= tol or abs(b - a) <= tol * (1.0 + abs(b)):
            return b
        if fa != fc and fb != fc:
            s = (
                (a * fb * fc) / ((fa - fb) * (fa - fc))
                + (b * fa * fc) / ((fb - fa) * (fb - fc))
                + (c * fa * fb) / ((fc - fa) * (fc - fb))
            )
        else:
            s = b - fb * (b - a) / (fb - fa)
        cond1 = not ((3.0 * a + b) / 4.0 <= s <= b or b <= s <= (3.0 * a + b) / 4.0)
        cond2 = mflag and abs(s - b) >= abs(b - c) / 2.0
        cond3 = (not mflag) and abs(s - b) >= abs(c - d) / 2.0
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol
        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False
        fs = fn(s)
        d = c
        c, fc = b, fb
        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa
    return b


class YieldCurve:
    """Zero/discount yield curve using log-linear discount-factor interpolation.

    Log-linear interpolation on DF(t) is equivalent to piecewise-constant instantaneous
    forward rates, ensuring strictly positive discount factors and monotone time decay
    under positive forward rates.
    """

    def __init__(self, valuation_date: date, nodes: list[YieldCurveNode]) -> None:
        if not nodes:
            raise ValueError("YieldCurve requires at least one node.")
        for n in nodes:
            if not (math.isfinite(n.tenor_years) and math.isfinite(n.discount_factor)):
                raise ValueError(f"Non-finite YieldCurveNode: {n}")
            if n.tenor_years < 0.0 or n.discount_factor <= 0.0:
                raise ValueError(f"Invalid YieldCurveNode: {n}")

        sorted_nodes = sorted(nodes, key=lambda n: n.tenor_years)
        for i in range(1, len(sorted_nodes)):
            if abs(sorted_nodes[i].tenor_years - sorted_nodes[i - 1].tenor_years) < 1e-12:
                raise ValueError(
                    f"Duplicate tenor {sorted_nodes[i].tenor_years} in YieldCurve nodes."
                )

        if sorted_nodes[0].tenor_years > 0.0:
            sorted_nodes.insert(0, YieldCurveNode(tenor_years=0.0, discount_factor=1.0))
        elif abs(sorted_nodes[0].discount_factor - 1.0) > 1e-12:
            raise ValueError("Discount factor at tenor 0.0 must equal 1.0.")

        self.valuation_date = valuation_date
        self.nodes = tuple(sorted_nodes)
        self._tenors = [n.tenor_years for n in sorted_nodes]
        self._log_dfs = [math.log(n.discount_factor) for n in sorted_nodes]

    def discount_factor(self, t: float) -> float:
        """Compute deterministic discount factor DF(t) for tenor t >= 0 in years."""
        if not math.isfinite(t):
            raise ValueError(f"Tenor must be finite, got {t}.")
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
        coupon-bearing par bonds at any valid coupon frequency (1, 2, 4, 12), solving
        intermediate gap coupons self-consistently under log-linear DF interpolation.
        """
        if frequency not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be one of (1, 2, 4, 12), got {frequency}.")
        if not par_quotes:
            raise ValueError("par_quotes cannot be empty.")

        for tenor, par_rate in par_quotes:
            if not (math.isfinite(tenor) and math.isfinite(par_rate)):
                raise ValueError(f"Non-finite par quote: ({tenor}, {par_rate}).")
            if tenor <= 0.0:
                raise ValueError(f"Tenor must be positive, got {tenor}.")

        quotes = sorted(par_quotes, key=lambda x: x[0])
        for i in range(1, len(quotes)):
            if abs(quotes[i][0] - quotes[i - 1][0]) < 1e-12:
                raise ValueError(f"Duplicate par curve tenor: {quotes[i][0]}.")

        step = 1.0 / frequency
        nodes: list[YieldCurveNode] = [YieldCurveNode(0.0, 1.0)]

        for tenor, par_rate in quotes:
            if tenor <= step + 1e-9:
                denom = 1.0 + par_rate * tenor
                if denom <= 0.0:
                    raise ValueError(
                        f"Implausible money-market par rate {par_rate} at tenor {tenor}."
                    )
                df_t = 1.0 / denom
                if not math.isfinite(df_t) or df_t <= 0.0:
                    raise ValueError(f"Non-positive bootstrapped discount factor at tenor {tenor}.")
                nodes.append(YieldCurveNode(tenor, df_t))
                continue

            temp_curve = cls(valuation_date, nodes)
            prev_pillar = nodes[-1].tenor_years
            log_df_prev = math.log(nodes[-1].discount_factor)

            # Backward coupon schedule from `tenor` with exact first-stub dt
            coupon_times: list[float] = []
            t = tenor
            while t > 1e-9:
                coupon_times.append(t)
                t -= step
            coupon_times.reverse()
            dts = [coupon_times[0]] + [
                coupon_times[i] - coupon_times[i - 1] for i in range(1, len(coupon_times))
            ]

            pv_known = 0.0
            gap_coupons: list[tuple[float, float]] = []
            for ct, dt in zip(coupon_times[:-1], dts[:-1]):
                if ct <= prev_pillar + 1e-12:
                    pv_known += (par_rate * dt) * temp_curve.discount_factor(ct)
                else:
                    gap_coupons.append((ct, dt))

            last_dt = dts[-1]
            final_factor = 1.0 + par_rate * last_dt
            if final_factor <= 0.0:
                raise ValueError(f"Implausible coupon factor at tenor {tenor}.")

            if not gap_coupons:
                df_t = (1.0 - pv_known) / final_factor
            else:
                span = tenor - prev_pillar

                def par_residual(df_cand: float) -> float:
                    log_df_cand = math.log(df_cand)
                    pv = pv_known + final_factor * df_cand
                    for ct, dt in gap_coupons:
                        w = (ct - prev_pillar) / span
                        df_ct = math.exp(log_df_prev + w * (log_df_cand - log_df_prev))
                        pv += (par_rate * dt) * df_ct
                    return pv - 1.0

                lo, hi = 1e-12, 10.0
                if par_residual(lo) > 0.0 or par_residual(hi) < 0.0:
                    raise ValueError(f"Unable to bracket positive discount factor at tenor {tenor}.")
                df_t = _brent_curve_root(par_residual, lo, hi, tol=1e-14)

            if not math.isfinite(df_t) or df_t <= 0.0:
                raise ValueError(f"Non-positive bootstrapped discount factor at tenor {tenor}.")
            nodes.append(YieldCurveNode(tenor, df_t))

        return cls(valuation_date, nodes)
