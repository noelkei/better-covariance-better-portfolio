"""Rule-based NYSE session calendar, 2016-2026 (Study B2 clock).

Used to define the common sessions and the close time (16:00 or 13:00 New York)
at which every B2 series is observed. It is cross-checked against exchange bars
rather than trusted on its own.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
# Unscheduled full-day closures inside the B2 period.
SPECIAL_CLOSURES = {date(2018, 12, 5): "National day of mourning, G. H. W. Bush",
                    date(2025, 1, 9): "National day of mourning, J. Carter"}


def _nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year):
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(day):
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def holidays(year):
    out = {
        _nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3),
        _easter(year) - timedelta(days=2), _last_weekday(year, 5, 0),
        _observed(date(year, 7, 4)), _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4), _observed(date(year, 12, 25)),
    }
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:          # NYSE does not observe on Friday Dec 31
        out.add(_observed(new_year))
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))
    out.update(d for d in SPECIAL_CLOSURES if d.year == year)
    return out


def early_closes(year):
    """13:00 closes: July 3, day after Thanksgiving, Christmas Eve (weekdays only)."""
    out = set()
    july3 = date(year, 7, 3)
    if july3.weekday() < 5 and date(year, 7, 4).weekday() < 5 and date(year, 7, 4).weekday() != 0:
        out.add(july3)
    out.add(_nth_weekday(year, 11, 3, 4) + timedelta(days=1))
    eve = date(year, 12, 24)
    if eve.weekday() < 5:
        out.add(eve)
    return out - holidays(year)


def sessions(start, end):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    closed = set().union(*(holidays(y) for y in range(start.year, end.year + 1)))
    day, out = start, []
    while day <= end:
        if day.weekday() < 5 and day not in closed:
            out.append(day)
        day += timedelta(days=1)
    return out


def close_time(day):
    """Official close of a session as an aware New York datetime."""
    hour = 13 if day in early_closes(day.year) else 16
    return datetime.combine(day, time(hour), NEW_YORK)
