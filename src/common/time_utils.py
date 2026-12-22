"""IST timezone utilities and NSE market session boundaries."""

from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

MARKET_OPEN = time(9, 15)
ORB_END = time(9, 30)
ENTRY_CUTOFF = time(13, 30)
HARD_SQUARE_OFF = time(15, 10)
MARKET_CLOSE = time(15, 30)


def now_ist() -> datetime:
    """Return current timezone-aware datetime in Asia/Kolkata."""
    return datetime.now(tz=IST)


def to_ist(dt: datetime) -> datetime:
    """Convert any datetime (naive assumed IST, or aware) to IST."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def is_entry_window(dt: datetime) -> bool:
    """Return True if dt is within 09:30 AM - 01:30 PM IST."""
    t = to_ist(dt).time()
    return ORB_END <= t <= ENTRY_CUTOFF


def is_square_off_time(dt: datetime) -> bool:
    """Return True if dt is at or after 03:10 PM IST."""
    return to_ist(dt).time() >= HARD_SQUARE_OFF
