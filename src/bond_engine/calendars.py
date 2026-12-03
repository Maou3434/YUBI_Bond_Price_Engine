"""Pluggable holiday calendars and business-day roll adjustments."""

from __future__ import annotations

from datetime import date, timedelta

from bond_engine.types import BusinessDayConvention


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-indexed) of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in month."""
    if month == 12:
        next_first = date(year + 1, 1, 1)
    else:
        next_first = date(year, month + 1, 1)
    last_day = next_first - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm for Western Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_us_fixed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _build_usny_holidays(start_year: int = 1990, end_year: int = 2075) -> frozenset[date]:
    holidays: set[date] = set()
    for y in range(start_year, end_year + 1):
        holidays.add(_observed_us_fixed(date(y, 1, 1)))   # New Year's Day
        holidays.add(_nth_weekday(y, 1, 0, 3))            # MLK Day
        holidays.add(_nth_weekday(y, 2, 0, 3))            # Washington's Birthday
        holidays.add(_easter_sunday(y) - timedelta(days=2))  # Good Friday (bond/equity market)
        holidays.add(_last_weekday(y, 5, 0))              # Memorial Day
        if y >= 2021:
            holidays.add(_observed_us_fixed(date(y, 6, 19)))  # Juneteenth
        holidays.add(_observed_us_fixed(date(y, 7, 4)))   # Independence Day
        holidays.add(_nth_weekday(y, 9, 0, 1))            # Labor Day
        holidays.add(_nth_weekday(y, 10, 0, 2))           # Columbus Day
        holidays.add(_observed_us_fixed(date(y, 11, 11)))  # Veterans Day
        holidays.add(_nth_weekday(y, 11, 3, 4))           # Thanksgiving
        holidays.add(_observed_us_fixed(date(y, 12, 25)))  # Christmas
    return frozenset(holidays)


def _build_target_holidays(start_year: int = 1990, end_year: int = 2075) -> frozenset[date]:
    holidays: set[date] = set()
    for y in range(start_year, end_year + 1):
        easter = _easter_sunday(y)
        holidays.add(date(y, 1, 1))                       # New Year's Day
        holidays.add(easter - timedelta(days=2))          # Good Friday
        holidays.add(easter + timedelta(days=1))          # Easter Monday
        holidays.add(date(y, 5, 1))                       # Labour Day
        holidays.add(date(y, 12, 25))                     # Christmas Day
        holidays.add(date(y, 12, 26))                     # St Stephen's Day
    return frozenset(holidays)


def _build_in_mumbai_holidays(start_year: int = 1990, end_year: int = 2075) -> frozenset[date]:
    """Fixed national & banking holidays for Mumbai (IN_MUMBAI) fixed-income settlement."""
    holidays: set[date] = set()
    for y in range(start_year, end_year + 1):
        holidays.add(date(y, 1, 26))   # Republic Day
        holidays.add(date(y, 5, 1))    # Maharashtra Day
        holidays.add(date(y, 8, 15))   # Independence Day
        holidays.add(date(y, 10, 2))   # Gandhi Jayanti
        holidays.add(date(y, 12, 25))  # Christmas
    return frozenset(holidays)


class HolidayCalendar:
    """Fast O(1) holiday calendar with standard ISDA business-day roll rules."""

    def __init__(
        self,
        name: str,
        holidays: frozenset[date] | set[date] = frozenset(),
        weekend_weekdays: frozenset[int] = frozenset({5, 6}),
    ) -> None:
        self.name = name
        self.holidays = frozenset(holidays)
        self.weekend_weekdays = frozenset(weekend_weekdays)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() in self.weekend_weekdays:
            return False
        return d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a date according to the specified business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if self.is_business_day(d):
            return d

        if convention in (
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
        ):
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_FOLLOWING
                and cur.month != d.month
            ):
                cur = d - timedelta(days=1)
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention in (
            BusinessDayConvention.PRECEDING,
            BusinessDayConvention.MODIFIED_PRECEDING,
        ):
            cur = d - timedelta(days=1)
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_PRECEDING
                and cur.month != d.month
            ):
                cur = d + timedelta(days=1)
                while not self.is_business_day(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def advance_business_days(self, d: date, offset: int) -> date:
        """Shift date by `offset` business days (positive=forward, negative=backward)."""
        cur = d
        step = 1 if offset >= 0 else -1
        remaining = abs(offset)
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


CALENDAR_REGISTRY: dict[str, HolidayCalendar] = {
    "NONE": HolidayCalendar("NONE", holidays=frozenset(), weekend_weekdays=frozenset()),
    "WEEKEND_ONLY": HolidayCalendar("WEEKEND_ONLY"),
    "USNY": HolidayCalendar("USNY", holidays=_build_usny_holidays()),
    "TARGET": HolidayCalendar("TARGET", holidays=_build_target_holidays()),
    "IN_MUMBAI": HolidayCalendar("IN_MUMBAI", holidays=_build_in_mumbai_holidays()),
}


def get_calendar(name: str) -> HolidayCalendar:
    """Resolve a built-in holiday calendar by name."""
    key = name.upper()
    if key not in CALENDAR_REGISTRY:
        raise ValueError(
            f"Unknown calendar '{name}'. Available: {sorted(CALENDAR_REGISTRY.keys())}"
        )
    return CALENDAR_REGISTRY[key]
