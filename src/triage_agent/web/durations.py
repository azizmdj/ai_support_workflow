"""Short, human-readable durations for the console: deadlines in the queue and on the card, and pack settings."""

from __future__ import annotations

from datetime import datetime

from ..config import parse_duration

MINUTES_PER_DAY = 24 * 60


def split_minutes(minutes: int) -> tuple[int, int, int]:
    """Whole minutes -> (days, hours, minutes)."""
    days, rest = divmod(minutes, MINUTES_PER_DAY)
    hours, mins = divmod(rest, 60)
    return days, hours, mins


def relative_due(due: datetime | None, now: datetime) -> str:
    """Two units, for the case card: "due in 1d 3h", "overdue by 2h 5m"."""
    if due is None:
        return "no deadline"
    seconds = int((due - now).total_seconds())
    days, hours, mins = split_minutes(abs(seconds) // 60)
    if days:
        span = f"{days}d {hours}h"
    elif hours:
        span = f"{hours}h {mins}m"
    else:
        span = f"{mins}m"
    return f"due in {span}" if seconds >= 0 else f"overdue by {span}"


def short_due(due: datetime | None, now: datetime) -> str:
    """One unit only, for the queue: "due in 2h", "1h late", "3d late"."""
    if due is None:
        return "no deadline"
    seconds = int((due - now).total_seconds())
    days, hours, mins = split_minutes(abs(seconds) // 60)
    if days:
        span = f"{days}d"
    elif hours:
        span = f"{hours}h"
    else:
        span = f"{mins}m"
    return f"due in {span}" if seconds >= 0 else f"{span} late"


def human_duration(value: str) -> str:
    """ "PT1H" -> "1 hour", "P15D" -> "15 days", "PT24H" -> "1 day". Text that is not a duration is shown as is."""
    try:
        delta = parse_duration(value)
    except ValueError:
        return value
    days, hours, mins = split_minutes(int(delta.total_seconds()) // 60)
    parts = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in ((days, "day"), (hours, "hour"), (mins, "minute")) if n]
    return " ".join(parts) or value
