"""Level-touch alerts: tell me when price REACHES a key level from levels.py.

Pure logic, no network and no config reads at call time beyond the defaults in
LevelAlertSettings. main.py feeds it the 5-minute frame it has ALREADY fetched
for the MACD analysis plus the SupportResistance it already built, so level
alerts cost zero extra Alpaca/Yahoo requests.

    events, new_state = check_levels(symbol, df_5m, sr, now, state, settings)
    text = format_events(symbol, events)

What counts as a touch
  A closed bar touches a level when the bar's price PATH comes within a
  tolerance (percent of the level) of it. The path is the bar's low..high
  extended to the previous bar's close, so a gap that jumps over a level
  between two bars still counts. Each event also says whether price came
  "from below" or "from above" the level.

What happens next (the reaction), judged on the bar CLOSE, margin = tol_pct
  * BREAK         closes beyond the level, on the other side from where it came
  * REJECTION     closes back on the side it came from
  * UNDECIDED     closes within the margin; a later close decides BREAK/REJECTION
  * RETEST HELD   after a BREAK, price returns to the level and closes on the new side
  * FAILED BREAK  after a BREAK, price closes back on the old side
Follow-ups are only watched for retest_bars bars.

Which bars are examined (state-driven, no re-alerts)
  * saved state:  bars that closed after the saved cursor (missed runs are
                  caught up, capped at catchup_min minutes back)
  * no state:     only bars that closed within max_age_min of `now`
  Per symbol/day the state remembers which level|session already alerted
  (optionally re-arming after rearm_min), and a daily alert cap.

Sessions (config.LEVEL_SESSIONS) decide which families are watched and with
what tolerance (regular session only; no level alerts after 16:00). A level
only counts for bars that start after it exists (pre-market levels from
09:30, opening range from 10:00), so a bar can never "touch" a level that it
helped to create.

Fewer alerts: levels that sit within levels.MERGE_PCT of each other are ONE
level ("PDL+PDC"), so a bar touching both alerts once; once any member of a
merged level has alerted, the whole level is considered alerted for the day.

The state dict is JSON-serialisable; check_levels never mutates the one you
pass in -- commit the returned one only after the alert was delivered.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import time as dt_time

import pandas as pd

import config
from levels import (
    OPENING_RANGE_END,
    PREMARKET_READY,
    SupportResistance,
    cluster_levels,
)

MIDNIGHT = dt_time(0, 0)

# First time of day (ET, bar start) from which a bar may touch each level.
VALID_FROM = {
    "PMH": PREMARKET_READY, "PML": PREMARKET_READY,
    "ORH": OPENING_RANGE_END, "ORL": OPENING_RANGE_END,
}
DYNAMIC = {"DH", "DL"}   # running day extremes: "touching" them is meaningless


# --------------------------------------------------------------------------
# Settings / data containers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionRule:
    name: str
    start: dt_time
    end: dt_time
    families: tuple
    tol_pct: float
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "SessionRule":
        return cls(d["name"], d["start"], d["end"], tuple(d["families"]),
                   float(d["tol_pct"]), bool(d.get("enabled", True)))

    def contains(self, t: dt_time) -> bool:
        return self.start <= t < self.end


@dataclass
class LevelAlertSettings:
    enabled: bool = config.LEVEL_ALERTS_ENABLED
    base_rule: str = config.BASE_RULE
    max_age_min: float = config.LEVEL_MAX_AGE_MIN
    catchup_min: float = config.LEVEL_CATCHUP_MIN
    rearm_min: float = config.LEVEL_REARM_MIN
    max_alerts_per_day: int = config.LEVEL_MAX_ALERTS_PER_DAY
    retest_bars: int = config.LEVEL_RETEST_BARS
    sessions: list = field(
        default_factory=lambda: [SessionRule.from_dict(d) for d in config.LEVEL_SESSIONS]
    )

    def session_for(self, t: dt_time) -> SessionRule | None:
        for rule in self.sessions:
            if rule.enabled and rule.contains(t):
                return rule
        return None


@dataclass(frozen=True)
class LevelEvent:
    symbol: str
    level: str            # "PDH", "ORL", ...
    value: float
    session: str
    bar_time: pd.Timestamp   # START of the bar that touched
    open: float
    high: float
    low: float
    close: float
    approach: str         # "from below" / "from above": side price came from
    outcome: str          # BREAK / REJECTION / UNDECIDED / RETEST HELD / FAILED BREAK
    trend: str = ""       # 5m MACD trend on the touch bar ("Up"/"Down"/"Neutral"); set by main.py


# --------------------------------------------------------------------------
# Level collection
# --------------------------------------------------------------------------
def collect_levels(df: pd.DataFrame, sr: SupportResistance,
                   now: pd.Timestamp) -> dict[str, tuple[float, dt_time]]:
    """{name: (value, valid_from)} of every static level available at `now`:
    the families levels.build_levels labelled (PDH PDL PDC, PMH PML from
    09:30, ORH ORL from 10:00 once complete). `df` and `now` are kept for
    API compatibility; no pivot or after-hours levels are produced."""
    values = {k: v for k, v in sr.labeled().items() if k not in DYNAMIC}
    return {name: (val, VALID_FROM.get(name, MIDNIGHT)) for name, val in values.items()}


# --------------------------------------------------------------------------
# Touch detection
# --------------------------------------------------------------------------
def _blocked(last, bar_end: pd.Timestamp, rearm_min: float) -> bool:
    """True if this level already alerted and may not alert again yet."""
    if last is None:
        return False
    return rearm_min <= 0 or (bar_end - pd.Timestamp(last)) < pd.Timedelta(minutes=rearm_min)


def _side(price: float, value: float, tol: float) -> str | None:
    """"above" / "below" when price is clear of the level by more than tol, else None."""
    if price > value + tol:
        return "above"
    if price < value - tol:
        return "below"
    return None


def _came_from(df: pd.DataFrame, ts: pd.Timestamp, value: float, tol: float) -> str:
    """Side of the last close before `ts` that was clear of the level."""
    before = df.loc[df.index < ts, "close"]
    clear = before[(before - value).abs() > tol]
    ref = clear.iloc[-1] if not clear.empty else df.at[ts, "open"]
    return "below" if ref <= value else "above"


def _follow_up(watch: dict, bar: pd.Series, tol: float) -> str | None:
    """Outcome this bar gives an open watch, or None if nothing happened yet."""
    value, origin = watch["value"], watch["side"]
    now_side = _side(bar["close"], value, tol)
    if now_side is None:
        return None
    if watch["kind"] == "UNDECIDED":
        return "REJECTION" if now_side == origin else "BREAK"
    # watching a break: `origin` is the side price came from before breaking
    if now_side == origin:
        return "FAILED BREAK"
    returned = bar["low"] <= value + tol if now_side == "above" else bar["high"] >= value - tol
    return "RETEST HELD" if returned else None


def _prev_touched(df: pd.DataFrame, ts: pd.Timestamp, members: list, levels: dict,
                  value: float, tol: float, step: pd.Timedelta) -> bool:
    """True if the bar right before `ts` already touched this level (same path
    rule as the touch test). The level must have existed at that earlier bar
    (e.g. ORH/ORL do not exist before 10:00), and the bars must be contiguous."""
    i = df.index.get_loc(ts)
    if i == 0 or df.index[i - 1] != ts - step:
        return False
    prev_ts = df.index[i - 1]
    if not any(levels[m][1] <= prev_ts.time() for m in members if m in levels):
        return False
    low, high = float(df["low"].iloc[i - 1]), float(df["high"].iloc[i - 1])
    if i >= 2 and df.index[i - 2] == prev_ts - step:      # include the gap from its prev close
        pc = float(df["close"].iloc[i - 2])
        low, high = min(low, pc), max(high, pc)
    return low <= value + tol and high >= value - tol


def check_levels(
    symbol: str,
    df: pd.DataFrame,
    sr: SupportResistance | None,
    now: pd.Timestamp,
    state: dict | None = None,
    settings: LevelAlertSettings | None = None,
) -> tuple[list[LevelEvent], dict]:
    """Return (new level events, updated state). `df` = closed 5m bars
    (open/high/low/close, US/Eastern index); `sr` = levels.build_levels(...)
    as of `now`. The input state is never mutated."""
    s = settings or LevelAlertSettings()
    if not s.enabled or df is None or df.empty or sr is None:
        return [], (state or {})

    step = pd.Timedelta(s.base_rule)
    day = str(now.date())
    st = copy.deepcopy(state) if state else {}
    if st.get("day") != day:                       # new trading day: forget yesterday's alerts
        st = {"day": day, "touched": {}, "count": 0, "cursor": st.get("cursor")}
    st.setdefault("touched", {})
    st.setdefault("count", 0)
    st.setdefault("watch", {})                     # open follow-ups: {"PDH|regular": {...}}

    closed = df.loc[(df.index + step) <= now]
    if closed.empty:
        return [], st

    cursor = st.get("cursor")
    if cursor:
        since = max(pd.Timestamp(cursor), now - pd.Timedelta(minutes=s.catchup_min))
    else:
        since = now - pd.Timedelta(minutes=s.max_age_min)
    new_bars = closed.loc[(closed.index + step) > since]

    levels = collect_levels(df, sr, now)
    prev_close = df["close"].shift(1)
    contiguous = df.index.to_series().diff() == step     # previous bar is the one right before

    events: list[LevelEvent] = []
    for ts, bar in new_bars.iterrows():
        rule = s.session_for(ts.time())
        if rule is None:
            continue
        pc = prev_close.loc[ts] if contiguous.loc[ts] else float("nan")
        has_pc = pc == pc                                   # not NaN
        low = min(bar["low"], pc) if has_pc else bar["low"]   # path = bar range + gap from prev close
        high = max(bar["high"], pc) if has_pc else bar["high"]
        ref = pc if has_pc else bar["open"]
        bar_end = ts + step
        prices = (float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]))

        def emit(label, value, side, outcome):
            if st["count"] >= s.max_alerts_per_day:
                return
            events.append(LevelEvent(symbol, label, value, rule.name, ts, *prices,
                                     "from " + side, outcome))
            st["count"] += 1

        # 1) follow-ups on levels that alerted earlier
        for key, w in list(st["watch"].items()):
            label, session = key.split("|")
            age = bar_end - pd.Timestamp(w["since"])
            if session != rule.name or age <= pd.Timedelta(0):
                continue
            if age > s.retest_bars * step:
                del st["watch"][key]
                continue
            outcome = _follow_up(w, bar, w["value"] * rule.tol_pct / 100.0)
            if outcome is None:
                continue
            emit(label, w["value"], w["side"], outcome)
            if outcome == "BREAK":                 # undecided -> broken: now wait for a retest
                st["watch"][key] = {**w, "kind": "BREAK", "since": bar_end.isoformat()}
            else:
                del st["watch"][key]

        # 2) first touches

        # Levels valid for this bar, near-coincident ones merged ("PDL+PDC").
        avail = [(n, levels[n][0]) for n in rule.families
                 if n in levels and ts.time() >= levels[n][1]]
        pending = []          # first touches on this bar: (label, value, side, outcome)
        for label, value in cluster_levels(avail):
            tol = value * rule.tol_pct / 100.0
            if not (low <= value + tol and high >= value - tol):
                continue

            keys = [f"{m}|{rule.name}" for m in label.split("+")]
            if any(_blocked(st["touched"].get(k), bar_end, s.rearm_min) for k in keys):
                continue
            side = _came_from(df, ts, value, tol)
            now_side = _side(bar["close"], value, tol)
            outcome = ("UNDECIDED" if now_side is None
                       else "REJECTION" if now_side == side else "BREAK")
            # Previous candle already touched this level: this is the same visit,
            # not a new one. Skip it (nothing recorded). A BREAK still alerts.
            if outcome != "BREAK" and _prev_touched(
                    df, ts, label.split("+"), levels, value, tol, step):
                continue
            pending.append((label, value, side, outcome))
            for k in keys:
                st["touched"][k] = bar_end.isoformat()
            if outcome != "REJECTION":
                st["watch"][f"{label}|{rule.name}"] = {
                    "kind": outcome, "value": value, "side": side, "since": bar_end.isoformat()}

        # UNDECIDED first touches send no message. The level is already marked as
        # touched and its watch is open (above), so a later BREAK / REJECTION
        # follow-up still alerts.
        for label, value, side, outcome in pending:
            if outcome == "UNDECIDED":
                continue
            emit(label, value, side, outcome)

    st["cursor"] = (closed.index[-1] + step).isoformat()
    return events, st


# --------------------------------------------------------------------------
# Message text (kept short; AlertManager posts it URL-safe, so '+' is fine)
# --------------------------------------------------------------------------
def _marker(e: LevelEvent) -> str:
    """⚪ undecided; 🟢 / 🔴 by which side of the level the bar closed on."""
    if e.outcome == "UNDECIDED" or (e.outcome == "REJECTION" and e.trend == "Neutral"):
        return "⚪"
    return "🟢" if e.close > e.value else "🔴"


def format_events(symbol: str, events: list[LevelEvent]) -> str:
    """One short line per (bar, outcome, approach, session). Levels that got the
    same result on the same bar are merged into one sentence:
    '🟢 QQQ BREAK PDC+PDH 667.60 and ORH 669.15 from below, close 669.45 (+0.28%, +0.04%) (10:20)'"""
    groups: dict[tuple, list[LevelEvent]] = {}
    for e in sorted(events, key=lambda e: e.bar_time):
        groups.setdefault((e.bar_time, e.outcome, e.approach, e.session), []).append(e)

    lines = []
    for (bar_time, outcome, approach, session), grp in groups.items():
        grp = sorted(grp, key=lambda e: e.value)
        tag = "" if session == "regular" else f" [{session}]"
        names = [f"{e.level} {e.value:.2f}" for e in grp]
        level_text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        dists = ", ".join(f"{(e.close / e.value - 1.0) * 100.0:+.2f}%" for e in grp)
        lines.append(f"{_marker(grp[0])} {symbol} {outcome} {level_text} {approach}, "
                     f"close {grp[0].close:.2f} ({dists}) ({bar_time:%H:%M}){tag}")
    return "\n".join(lines)
