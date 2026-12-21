"""Swing high/low levels and running day high/low, for day-trading level alerts.

Pure functions (no network, no state). levelAlerts.py calls them; they only
read the closed 5-minute frame main.py has already fetched.

Swing levels  (swing_levels)
  * Rolling window: the last `lookback_hours` (24) of closed 5m bars, extended
    hours and overnight included, so swings exist at any time of day. A missing
    bar inside a swing's window disqualifies that swing.
  * A swing HIGH is a bar whose high is above the `left` bars before it and at
    least the `right` bars after it (swing LOW: mirror image). It is only known
    once the last of the `right` bars has CLOSED, so a swing never repaints, and
    the level is valid from that moment: a bar can never "touch" a swing it
    helped to create.
  * Size filter: the swing must be at least `min_move_pct` % away from the last
    accepted opposite swing (or, for the first one, from the window's extreme
    so far). Defaults to 0.04% (about 0.3 points on SPY).
  * A swing stays a level until a bar CLOSES beyond it. That bar is still
    checked against it (so the break is reported); later bars are not.
  * At most `keep` unbroken swings per side, plus any broken in the last
    `recent_broken_min` minutes (so a break just seen is never lost).
  * Names carry the swing bar's time: SWH10:15 / SWL10:40 ('-1' added for a swing
    from the previous calendar day, e.g. SWH23:20-1). Each swing is its own
    level, so the "already alerted" memory of one swing never blocks the next.

Day high/low  (day_extremes_before)
  * Regular-session high/low of the bars BEFORE the one being judged, so the
    bar cannot touch an extreme it just made. Only from DAYX_START (11:30).

Both are plain data for the existing alert engine; nothing here sends alerts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import time as dt_time

import pandas as pd

import config

REGULAR_START = dt_time(9, 30)
DAYX_START = getattr(config, "DAYX_START", dt_time(11, 30))   # day high/low from here


@dataclass(frozen=True)
class Swing:
    kind: str                       # "H" (swing high) or "L" (swing low)
    bar: pd.Timestamp               # START of the swing bar
    value: float                    # its high (H) or low (L)
    confirmed: pd.Timestamp         # END of the last confirming bar: valid from here
    broken: pd.Timestamp | None     # START of the first bar that closed beyond it


# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------
def family(name: str) -> str:
    """Level family: letters before any digits/time ('SWH10:15' -> 'SWH', 'PDH' -> 'PDH')."""
    m = re.match(r"[A-Za-z]+", name)
    return m.group() if m else name


def pretty_level(name: str) -> str:
    """Reader-friendly name for swing / day levels; other codes unchanged."""
    m = re.fullmatch(r"SW([HL])(\d\d:\d\d)(-1)?", name)
    if m:
        when = m.group(2) + (" yesterday" if m.group(3) else "")
        return f"swing {'high' if m.group(1) == 'H' else 'low'} {when}"
    return {"DH": "day high", "DL": "day low"}.get(name, name)


def pretty_label(label: str) -> str:
    """pretty_level for a merged label such as 'PMH+SWH10:15'."""
    return "+".join(pretty_level(p) for p in label.split("+"))


# --------------------------------------------------------------------------
# Swings
# --------------------------------------------------------------------------
def find_swings(df: pd.DataFrame, now: pd.Timestamp, left: int, right: int,
                min_move_pct: float, step: pd.Timedelta,
                lookback_hours: float = 24) -> list[Swing]:
    """Confirmed swing highs/lows of the last `lookback_hours` before `now`
    (any session), oldest first. Only bars that have closed by `now` are used."""
    mask = ((df.index >= now - pd.Timedelta(hours=lookback_hours))
            & ((df.index + step) <= now))
    bars = df.loc[mask]
    n = len(bars)
    if n < left + right + 1:
        return []

    idx = bars.index
    hi = bars["high"].to_numpy(dtype=float)
    lo = bars["low"].to_numpy(dtype=float)
    cl = bars["close"].to_numpy(dtype=float)

    swings: list[Swing] = []
    last_h = last_l = None               # last accepted swing high / low value
    for i in range(left, n - right):
        if idx[i + right] - idx[i - left] != step * (left + right):
            continue                      # a missing bar inside the window: skip
        confirmed = idx[i + right] + step

        for kind in ("H", "L"):
            if kind == "H":
                ok = hi[i] > hi[i - left:i].max() and hi[i] >= hi[i + 1:i + right + 1].max()
                value = hi[i]
                ref = last_l if last_l is not None else lo[:i + 1].min()
                move = (value - ref) / value * 100.0
            else:
                ok = lo[i] < lo[i - left:i].min() and lo[i] <= lo[i + 1:i + right + 1].min()
                value = lo[i]
                ref = last_h if last_h is not None else hi[:i + 1].max()
                move = (ref - value) / value * 100.0
            if not ok or move < min_move_pct:
                continue

            after = (idx >= confirmed) & ((cl > value) if kind == "H" else (cl < value))
            broken = idx[after][0] if after.any() else None
            swings.append(Swing(kind, idx[i], round(float(value), 2), confirmed, broken))
            if kind == "H":
                last_h = value
            else:
                last_l = value
    return swings


def swing_levels(df: pd.DataFrame, now: pd.Timestamp, left: int | None = None,
                 right: int | None = None, min_move_pct: float | None = None,
                 keep: int | None = None, recent_broken_min: float | None = None,
                 base_rule: str | None = None,
                 lookback_hours: float | None = None) -> dict[str, tuple]:
    """{name: (value, valid_from, valid_to)} of the swing levels in force at
    `now`. valid_from / valid_to are Timestamps (bar START of the confirming /
    the breaking bar): a bar may touch the level when valid_from <= its start
    <= valid_to (valid_to None = still unbroken). Defaults come from config.SWING_*."""
    left = config.SWING_LEFT if left is None else left
    right = config.SWING_RIGHT if right is None else right
    min_move_pct = config.SWING_MIN_MOVE_PCT if min_move_pct is None else min_move_pct
    keep = config.SWING_KEEP if keep is None else keep
    recent_broken_min = (config.SWING_RECENT_BROKEN_MIN if recent_broken_min is None
                         else recent_broken_min)
    lookback_hours = (getattr(config, "SWING_LOOKBACK_HOURS", 24)
                      if lookback_hours is None else lookback_hours)
    step = pd.Timedelta(base_rule or config.BASE_RULE)

    swings = find_swings(df, now, left, right, min_move_pct, step, lookback_hours)
    out: dict[str, tuple] = {}
    recent_from = now - pd.Timedelta(minutes=recent_broken_min)
    for kind in ("H", "L"):
        side = [s for s in swings if s.kind == kind]
        live = [s for s in side if s.broken is None][-keep:]
        recent = [s for s in side if s.broken is not None and s.broken >= recent_from]
        for s in live + recent:
            suffix = "" if s.bar.date() == now.date() else "-1"     # previous calendar day
            out[f"SW{kind}{s.bar:%H:%M}{suffix}"] = (s.value, s.confirmed, s.broken)
    return out


# --------------------------------------------------------------------------
# Day high / low
# --------------------------------------------------------------------------
def day_extremes_before(df: pd.DataFrame, ts: pd.Timestamp) -> tuple[float, float] | None:
    """(day high, day low) of the regular-session bars that started BEFORE `ts`
    on ts's day, or None before DAYX_START / when there are none."""
    if ts.time() < DAYX_START:
        return None
    day = df.loc[(df.index.date == ts.date()) & (df.index.time >= REGULAR_START)
                 & (df.index < ts)]
    if day.empty:
        return None
    return float(day["high"].max()), float(day["low"].min())
