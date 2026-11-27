"""Filing-deadline calendar (AEAT quarterly/annual models) with roll-forward.

If the last day of a filing window falls on a Saturday, Sunday or national
holiday it moves to the next working day (Ley 39/2015 art. 30.5). Regional and
local holidays are not modelled — questions that hinge on them are abstention
cases.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

from ..config import load_yaml


@lru_cache(maxsize=1)
def _p() -> dict:
    return load_yaml("es_tax_params.yaml")


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def national_holidays(year: int) -> set[date]:
    days = {date(year, int(md[:2]), int(md[3:])) for md in _p()["national_holidays_fixed"]}
    days.add(easter_sunday(year) - timedelta(days=2))  # Viernes Santo
    return days


def is_working_day(d: date) -> bool:
    return d.weekday() < 5 and d not in national_holidays(d.year)


def roll_forward(d: date) -> date:
    while not is_working_day(d):
        d += timedelta(days=1)
    return d


def quarterly_deadline(year: int, quarter: str) -> date:
    """Last day to file Modelo 303/130 for `quarter` ('Q1'..'Q4') of `year`."""
    w = _p()["filing_calendar"]["quarterly"][quarter]
    y = year + 1 if w.get("next_year") else year
    d = date(y, w["month"], w["end_day"])
    return roll_forward(d) if _p()["filing_calendar"]["roll_forward_non_working"] else d


def annual_390_deadline(year: int) -> date:
    w = _p()["filing_calendar"]["annual_390"]
    return roll_forward(date(year + 1, w["month"], w["end_day"]))
