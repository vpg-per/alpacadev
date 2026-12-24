"""All tunable settings in one place. Every module reads its *defaults* from
here, but every public function also accepts explicit overrides, so another
project can import the modules and ignore this file entirely."""

from datetime import time as dt_time
from zoneinfo import ZoneInfo

try:  # Alpaca is only needed by alaDataManager; keep config importable without it.
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    BASE_TIMEFRAME = TimeFrame(5, TimeFrameUnit.Minute)
except ImportError:  # pragma: no cover
    BASE_TIMEFRAME = None

# ---- Market / data ---------------------------------------------------------
SYMBOL = "SPY"                           # single-symbol default used by data helpers
SYMBOLS = ["SPY"]   
LOOKBACK_DAYS = 10                       # calendar days of 5m bars (>= 5 sessions for the 5DH/5DL fallback levels)
BASE_RULE = "5min"                       # pandas rule matching BASE_TIMEFRAME
EASTERN = ZoneInfo("America/New_York")   # zoneinfo: no .localize() pitfalls

# Feeds in priority order (earlier feeds win on overlapping timestamps).
# "sip" = regular + extended hours; "boats" = overnight. Add "iex" as a
# fallback if you lack "sip" access.
FEEDS = ["sip", "boats"]

# Alpaca plans without real-time SIP refuse any query that reaches the most
# recent ~15 minutes ("subscription does not permit querying recent SIP data").
# Alpaca requests are therefore capped at (now - ALPACA_END_LAG_MIN); the Yahoo
# patch fills that gap in live runs. Set to 0 if your plan has real-time SIP.
ALPACA_END_LAG_MIN = 16

# Alpaca columns dropped on ingest. Volume is KEPT (needed for VWAP).
ALPACA_DROP_COLUMNS = ["vwap", "trade_count"]

# Hours Yahoo covers. Used for the Yahoo patch gate and the Yahoo hour mask.
EXTENDED_START = dt_time(4, 0)
EXTENDED_END = dt_time(20, 0)
YAHOO_RECENT_MINUTES = 30

# (display label, pandas resample rule) pairs (kept for other modules)
RESAMPLE_RULES = [("15-Minute", "15min"), ("30-Minute", "30min"), ("1-Hour", "1h")]

# ---- Strategy --------------------------------------------------------------
# Higher timeframes built from the 5m base data. Each gets MACD (plus any
# indicators configured for it below). Add "1h" here if you want it back.
TIMEFRAMES = ["15min", "30min"]

# Timeframes whose MACD must AGREE with a 5m flip before an alert is sent.
# Use [] to disable confirmation.
CONFIRM_RULES = ["15min", "30min"]

MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9

# Indicators that generate alerts. Each one listed is computed and checked on
# its own (flip on the signal timeframe, EMA filter, confirmation timeframes),
# and each can produce its own alert line. An indicator that is NOT listed is
# neither computed nor checked.
#   ["macd"]           -> MACD only (the original behaviour)
#   ["rsi"]            -> RSI only: no MACD columns at all
#   ["macd", "rsi"]    -> both, independently
# Available names: the trend indicators registered in indicators.TREND_COLUMNS.
SIGNAL_INDICATORS = ["macd"]

# Parameters per indicator (keyword arguments of the indicator function).
# MACD takes its parameters from MACD_FAST / MACD_SLOW / MACD_SIGNAL above.
# RSI trend: Up = RSI above its signal line (EMA of RSI) AND above `midline`;
# Down = below both; else Neutral.
INDICATOR_PARAMS = {
    "rsi": {"period": 14, "signal": 9, "midline": 50.0},
}
MIN_BARS = 60                            # 5m bars needed before trusting signals
MAX_SIGNAL_AGE_MIN = 10                  # ignore flips older than this

# 5m EMAs (columns ema_9 / ema_21 on the 5m frame). With EMA_FILTER on, a
# bullish flip also needs EMA_FAST > EMA_SLOW and a bearish flip needs
# EMA_FAST < EMA_SLOW on the flip bar.
EMA_FAST, EMA_SLOW = 9, 21
EMA_FILTER = True

# Confirmation-timeframe MACD trends that allow each 5m flip direction. Each
# timeframe in CONFIRM_RULES (15min and 30min) must be one of these values:
# Bullish (Up) needs Up or Neutral, Bearish (Down) needs Down or Neutral.
# Use ("Up",) / ("Down",) for the strict version.
HTF_CONFIRM = {
    "Up": ("Up", "Neutral"),
    "Down": ("Down", "Neutral"),
}

# Extra indicators, per timeframe. Key = timeframe rule ("5min", "15min", ...)
# or "*" for all timeframes; value = list of (name, params) from
# indicators.INDICATORS. Example:
#   {"5min": [("vwap", {})], "*": [("ema", {"periods": (50,)})]}
EXTRA_INDICATORS: dict = {}

# ---- Alert state (what was already alerted) --------------------------------
# GitHub Actions runners are discarded after each run, so the state must live
# outside the runner. "auto" = Postgres when the DATABASE_URL env var is set
# (e.g. your Neon database), otherwise the local JSON file below (own machine).
# Force with "postgres" or "file".
STATE_BACKEND = "auto"
STATE_FILE = ".alert_state.json"         # file backend only
STATE_TABLE = "alert_state"              # Postgres table (created automatically)
STATE_KEY = "alpaca_alerts"              # row id: use another key per project/environment

# ---- Level-touch alerts (levelAlerts.py) -----------------------------------
# Alert when a bar's price path TOUCHES a level from levels.py. Runs inside
# main.py on the 5m frame that was already fetched for the MACD analysis.
LEVEL_ALERTS_ENABLED = True
LEVEL_RULE = "15min"          # bars for level touches, swings and their MACD filter (must be in TIMEFRAMES)
LEVEL_MAX_AGE_MIN = 10        # no saved state: only bars that closed within this many minutes
LEVEL_CATCHUP_MIN = 10        # with saved state: also catch bars missed by skipped runs, up to this old
LEVEL_REARM_MIN = 0           # 0 = each level alerts once per day; N = may alert again after N min
LEVEL_MAX_ALERTS_PER_DAY = 50 # per symbol, all levels together (follow-ups count too)
LEVEL_RETEST_BARS = 2         # LEVEL_RULE bars (2 x 15m = 30 min) to wait for a follow-up after Undecided / Break
LEVEL_SYMBOLS = ["SPY", "GLD"]   # level alerts only for these; [] = none

# LEVEL_RULE (15m) MACD confirmation of level alerts (main.py). Direction = side the bar closed
# on (above = bullish, below = bearish). MACD Up drops bearish alerts, MACD Down
# drops bullish ones, and Neutral drops both. Applies to every outcome except
# UNDECIDED.
LEVEL_MACD_FILTER = True

# Day high/low (DH/DL): regular-session extreme BEFORE the bar, from DAYX_START.
# They keep moving, so they may alert again after this many minutes.
DAYX_START = dt_time(11, 30)
LEVEL_DAYX_REARM_MIN = 30

# Swing high/low levels (swing.py): last 24h of LEVEL_RULE bars, any session, confirmed
# swings only. A swing = highest/lowest of SWING_LEFT bars before and SWING_RIGHT
# bars after; it must be SWING_MIN_MOVE_PCT % away from the previous opposite
# swing. Keep the last SWING_KEEP unbroken swings per side.
SWING_ENABLED = True
SWING_LEFT = 3
SWING_RIGHT = 3
SWING_MIN_MOVE_PCT = 0.04     # % of price (about 0.3 points on SPY)
SWING_KEEP = 2
SWING_LOOKBACK_HOURS = 24     # swings come from this many hours of bars (any session)
SWING_RECENT_BROKEN_MIN = 60  # a swing broken this recently is still checked

# MACD alerts are NOT time-limited (they also fire after 16:00 ET). Level-touch
# alerts only fire inside the ENABLED sessions below (pre-market is off).

# Sessions. A bar is judged by the session its START time falls in; sessions
# that are disabled (or gaps between them) produce no level alerts.
#   families : level names to watch in that session (static levels only):
#              PDH PDL PDC (previous day high/low/close),
#              PMH PML (pre-market, from 09:30), ORH ORL (opening range, from
#              10:00, only once the 09:55 bar is in the data).
#              SWH SWL (confirmed swing high/low, see swing.py) and
#              DH DL (day high/low before the bar, from DAYX_START).
#              Levels within 0.03% of each other count as one ("PDL+PDC").
#   tol_pct  : a touch = the bar's price path comes within this % of the level.
#              Also the margin a bar must CLOSE beyond a level to count as a
#              Break (other side) or Rejection (same side), else Undecided.
_SWING_ONLY = ["SWH", "SWL"]
LEVEL_SESSIONS = [
    {"name": "regular", "start": dt_time(9, 30), "end": dt_time(16, 0), "enabled": True,
     "tol_pct": 0.03,
     "families": ["PDH", "PDL", "PDC", "PMH", "PML", "ORH", "ORL", "SWH", "SWL", "DH", "DL"]},
    # Swing alerts after hours and overnight (pre-market is disabled). Extended-hours bars are thin, so the touch
    # tolerance is wider. Sessions cannot wrap midnight, hence two overnight rows.
    # lag_min: overnight bars come from Alpaca "boats" only (no Yahoo patch) and
    # arrive 15+ min late, so bars up to that much older are still alerted.
    {"name": "premarket", "start": dt_time(4, 0), "end": dt_time(9, 30), "enabled": False,
     "tol_pct": 0.05, "families": _SWING_ONLY},
    {"name": "afterhours", "start": dt_time(16, 0), "end": dt_time(20, 0), "enabled": True,
     "tol_pct": 0.05, "families": _SWING_ONLY},
    {"name": "overnight", "start": dt_time(20, 0), "end": dt_time(23, 59, 59), "enabled": True,
     "tol_pct": 0.05, "lag_min": 30, "families": _SWING_ONLY},
    {"name": "overnight", "start": dt_time(0, 0), "end": dt_time(4, 0), "enabled": True,
     "tol_pct": 0.05, "lag_min": 30, "families": _SWING_ONLY},
]
