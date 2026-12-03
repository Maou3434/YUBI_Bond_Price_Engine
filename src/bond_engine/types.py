"""Domain enums and immutable data models for fixed-income pricing and elasticity."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"


class BusinessDayConvention(str, Enum):
    """Business-day roll conventions for payment dates."""

    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    MODIFIED_PRECEDING = "Modified Preceding"


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMIANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    """Irregular coupon stub placement and length."""

    SHORT_FRONT = "ShortFront"
    LONG_FRONT = "LongFront"
    SHORT_BACK = "ShortBack"
    LONG_BACK = "LongBack"


class BondType(str, Enum):
    """Supported bond payoff structures."""

    FIXED = "Fixed"
    ZERO_COUPON = "ZeroCoupon"
    AMORTIZING = "Amortizing"
    STEP_UP = "StepUp"
    FLOATING = "Floating"


class Compounding(str, Enum):
    """Yield compounding conventions."""

    COMPOUNDED = "Compounded"
    SIMPLE = "Simple"
    CONTINUOUS = "Continuous"


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single contractual bond cash flow separating accrual period from payment date."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_amount: float
    principal_amount: float
    notional_before: float
    coupon_rate: float
    is_maturity: bool = False

    @property
    def total_amount(self) -> float:
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Complete contractual term-sheet specification for a bond instrument."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    face_value: float = 100.0
    frequency: Frequency = Frequency.SEMIANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "NONE"
    end_of_month: bool = False
    stub_type: StubType = StubType.SHORT_FRONT
    ex_dividend_days: int = 0
    bond_type: BondType = BondType.FIXED
    # Optional schedules for structured/non-bullet bonds:
    # - amortization_schedule: mapping from payment/accrual end ISO date or date to principal fraction repaid (0..1 of initial face)
    amortization_schedule: tuple[tuple[date, float], ...] = ()
    # - step_up_schedule: sorted (effective_date, new_annual_coupon_rate) pairs
    step_up_schedule: tuple[tuple[date, float], ...] = ()
    # - floating-rate parameters
    spread: float = 0.0
    floor_rate: float | None = None
    cap_rate: float | None = None
    dated_date: date | None = None


@dataclass(frozen=True, slots=True)
class YieldCurveNode:
    """Discount curve node with tenor in years and discount factor."""

    tenor_years: float
    discount_factor: float


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Full pricing, yield, risk, and schedule breakdown for one bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    current_yield: float
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    dv01: float
    z_spread: float | None
    is_ex_dividend: bool
    cash_flows: tuple[CashFlow, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class BidOrder:
    """Primary-issuance investor limit order."""

    investor_id: str
    limit_price: float
    quantity: float


@dataclass(frozen=True, slots=True)
class ElasticityResult:
    """Price elasticity of demand metrics around a reference price/yield."""

    reference_price: float
    quantity_demanded: float
    point_elasticity: float
    arc_elasticity: float
    regime: str


@dataclass(frozen=True, slots=True)
class ClearingResult:
    """Deterministic uniform-price book-building clearing output."""

    supply: float
    clearing_price: float
    clearing_yield: float | None
    total_demand: float
    total_allocated: float
    bid_to_cover: float
    issuer_proceeds: float
    point_elasticity_at_clear: float
    arc_elasticity_band: float
    allocations: tuple[tuple[str, float, float], ...]
