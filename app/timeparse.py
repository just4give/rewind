"""Find the time window a question is about, in the user's time zone (the board itself runs on UTC).
Handles: '4pm', 'at 16:37', 'around 2:14', 'this morning/afternoon/evening', 'today', 'yesterday',
'last N minutes/hours', 'last hour', 'just now', 'recently'. Returns (t0, t1, label) or (None, None, None)."""
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config

TZ = ZoneInfo(config.TIMEZONE)
CLOCK = re.compile(r"\b(?:at|around|about|near|by|after|before|since)?\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?=\W|$)", re.I)
PARTS = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 22), "night": (20, 30)}


def window(question, now=None):
    q = question.lower()
    now = now or datetime.now(TZ)
    day = now
    if "yesterday" in q:
        day = now - timedelta(days=1)

    m = re.search(r"\b(?:last|past)\s+(\d+)\s*(min|minute|minutes|hour|hours|hr|hrs)\b", q)
    if m:
        n = int(m.group(1)); unit = m.group(2)
        delta = timedelta(hours=n) if unit.startswith("h") else timedelta(minutes=n)
        return (now - delta).timestamp(), now.timestamp(), f"the last {n} {'hour' if unit.startswith('h') else 'minute'}{'s' if n > 1 else ''}"
    if re.search(r"\b(last|past) hour\b", q):
        return (now - timedelta(hours=1)).timestamp(), now.timestamp(), "the last hour"
    if re.search(r"\b(just now|recently|a moment ago|minute ago)\b", q):
        return (now - timedelta(minutes=10)).timestamp(), now.timestamp(), "the last 10 minutes"

    for m in CLOCK.finditer(q):
        h, mi, se, ap = m.group(1), m.group(2), m.group(3), m.group(4)
        if not mi and not ap:
            continue                                   # bare numbers ("2 cars") are not times
        h, mi, se = int(h), int(mi or 0), int(se or 0)
        if ap:
            ap = ap.replace(".", "")
            if ap == "pm" and h < 12: h += 12
            if ap == "am" and h == 12: h = 0
        elif h < 7 and h + 12 <= now.hour:            # "2:14" in the afternoon means 14:14
            h += 12
        if h > 23 or mi > 59:
            continue
        t = day.replace(hour=h, minute=mi, second=se, microsecond=0)
        if t > now and "yesterday" not in q:
            t -= timedelta(days=1)                     # "at 11pm" asked at 1am = last night
        span = timedelta(minutes=2) if m.group(2) else timedelta(minutes=30)   # '4pm' is vaguer than '16:37'
        return (t - span).timestamp(), (t + span).timestamp(), t.strftime("%-I:%M %p").lower()

    for part, (a, b) in PARTS.items():
        if part in q:
            start = day.replace(hour=a % 24, minute=0, second=0, microsecond=0)
            end = start + timedelta(hours=b - a)
            return start.timestamp(), min(end, now).timestamp(), f"{'yesterday' if day != now else 'this'} {part}"
    if "yesterday" in q:
        start = day.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.timestamp(), (start + timedelta(days=1)).timestamp(), "yesterday"
    if "today" in q:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.timestamp(), now.timestamp(), "today"
    return None, None, None
