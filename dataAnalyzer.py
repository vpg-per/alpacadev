"""Multi-timeframe trend-flip analysis across 5m / 15m / 30m. Network-free at
its core:

    SignalAnalyzer(settings).analyze_frame(symbol, df_5m, now=None)   # pure, testable
    SignalAnalyzer(settings).analyze(symbol, now=None)                # fetches via Alpaca

`now` is the "as of" time (tz-aware). Leave it None for live use; pass a past
timestamp to replay what the analyzer would have seen then (debugging).

Which indicators generate alerts is configuration (config.SIGNAL_INDICATORS,
or AnalyzerSettings(indicators=[...])): "macd", "rsi" or both. Each listed
indicator is computed on every timeframe and checked independently; one that
is not listed is neither computed nor checked.

Default alert rules for an indicator X (config.py), shown for MACD:
  Bullish: 5m X trend changed from Down/Neutral to Up, AND 5m EMA9 > EMA21,
           AND 15m X trend is Up or Neutral, AND 30m X trend is Up or Neutral.
  Bearish: 5m X trend changed from Up/Neutral to Down, AND 5m EMA9 < EMA21,
           AND 15m X trend is Down or Neutral, AND 30m X trend is Down or Neutral.
The flip bar must also be fresh (config.MAX_SIGNAL_AGE_MIN).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Mapping

import pandas as pd

import config
from barUtils import drop_incomplete_last_candle, resample_many
from indicators import INDICATORS, TREND_COLUMNS, add_ema, apply_indicators

log = logging.getLogger(__name__)


@dataclass
class AnalyzerSettings:
    base_rule: str = config.BASE_RULE
    timeframes: list = field(default_factory=lambda: list(config.TIMEFRAMES))
    confirm_rules: list = field(default_factory=lambda: list(config.CONFIRM_RULES))
    macd_fast: int = config.MACD_FAST
    macd_slow: int = config.MACD_SLOW
    macd_signal: int = config.MACD_SIGNAL
    ema_periods: tuple = (config.EMA_FAST, config.EMA_SLOW)   # (fast, slow), base timeframe only
    ema_filter: bool = config.EMA_FILTER
    min_bars: int = config.MIN_BARS
    max_signal_age_min: float = config.MAX_SIGNAL_AGE_MIN
    htf_confirm: Mapping[str, tuple] = field(default_factory=lambda: dict(config.HTF_CONFIRM))
    # {"5min": [...], "15min": [...], "*": [...]} of (name, params); see config.EXTRA_INDICATORS
    extra_indicators: Mapping[str, list] = field(
        default_factory=lambda: {k: list(v) for k, v in config.EXTRA_INDICATORS.items()}
    )
    # Trend indicators that generate alerts, e.g. ["macd"], ["rsi"], ["macd", "rsi"].
    indicators: list = field(
        default_factory=lambda: list(getattr(config, "SIGNAL_INDICATORS", ["macd"]))
    )
    # {"rsi": {"period": 14, ...}}; MACD uses macd_fast / macd_slow / macd_signal
    # unless an explicit "macd" entry is given here.
    indicator_params: Mapping[str, dict] = field(
        default_factory=lambda: {
            k: dict(v) for k, v in getattr(config, "INDICATOR_PARAMS", {}).items()
        }
    )

    def __post_init__(self):
        unknown = set(self.confirm_rules) - set(self.timeframes)
        if unknown:
            raise ValueError(f"confirm_rules {sorted(unknown)} not in timeframes {self.timeframes}")
        if len(self.ema_periods) != 2:
            raise ValueError("ema_periods must be (fast, slow)")
        if isinstance(self.extra_indicators, (list, tuple)):  # legacy: list applies to all timeframes
            self.extra_indicators = {"*": list(self.extra_indicators)}
        self.indicators = list(dict.fromkeys(self.indicators))   # keep order, drop duplicates
        if not self.indicators:
            raise ValueError("indicators is empty: list at least one of " + ", ".join(sorted(TREND_COLUMNS)))
        bad = [n for n in self.indicators if n not in TREND_COLUMNS]
        if bad:
            raise ValueError(f"indicators {bad} cannot generate signals; available: {sorted(TREND_COLUMNS)}")

    @property
    def ema_cols(self) -> tuple[str, str]:
        return tuple(f"ema_{p}" for p in self.ema_periods)

    def params_for(self, name: str) -> dict:
        """Keyword arguments for indicator `name`."""
        if name == "macd":
            params = {"fast": self.macd_fast, "slow": self.macd_slow, "signal": self.macd_signal}
            params.update(self.indicator_params.get("macd", {}))
            return params
        return dict(self.indicator_params.get(name, {}))


@dataclass
class Signal:
    """One alertable flip found by one indicator."""
    indicator: str                                  # "macd", "rsi", ...
    direction: str                                  # "Up" (bullish) / "Down" (bearish)
    row: pd.Series                                  # latest row of the signal timeframe
    htf_rows: dict[str, pd.Series] = field(default_factory=dict)   # latest row per higher timeframe


@dataclass
class AnalysisResult:
    symbol: str
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)  # {"5min": df, "15min": df, ...}
    signals: list[Signal] = field(default_factory=list)            # one per indicator that fired
    ema_cols: tuple = ()                        # names of the (fast, slow) EMA columns on the 5m frame
    reason: str = ""                            # why there is no alert (for logging)

    @property
    def has_signal(self) -> bool:
        return bool(self.signals)

    # Single-signal views (first signal) kept for callers written when MACD was
    # the only indicator.
    @property
    def signal_row(self) -> pd.Series | None:
        return self.signals[0].row if self.signals else None

    @property
    def htf_rows(self) -> dict[str, pd.Series]:
        return self.signals[0].htf_rows if self.signals else {}

    @property
    def direction(self) -> str | None:
        return self.signals[0].direction if self.signals else None


def trend_flip(
    row: pd.Series, trend_col: str = "MACDTrend", cross_col: str = "macdtrend_cross"
) -> str | None:
    """Up (bullish) if the bar's trend label just changed from Down/Neutral to
    Up; Down (bearish) if it just changed from Up/Neutral to Down; else None.
    Defaults read the MACD columns; pass the indicator's own columns
    (indicators.TREND_COLUMNS) for others."""
    trend, cross = row[trend_col], row[cross_col]
    if trend == "Up" and cross > 0:
        return "Up"
    if trend == "Down" and cross < 0:
        return "Down"
    return None


def is_signal_fresh(
    bar_start: pd.Timestamp,
    base_rule: str = "5min",
    max_age_min: float = 10,
    now: pd.Timestamp | None = None,
) -> bool:
    """True if the bar closed within the last `max_age_min` minutes."""
    now = now if now is not None else pd.Timestamp.now(tz=bar_start.tz)
    bar_end = bar_start + pd.Timedelta(base_rule)
    return (now - bar_end) <= pd.Timedelta(minutes=max_age_min)


class SignalAnalyzer:
    """Stateless between calls: results are returned, nothing is cached on
    the instance, so one instance can safely handle many symbols."""

    def __init__(
        self,
        settings: AnalyzerSettings | None = None,
        fetcher: Callable[..., pd.DataFrame] | None = None,
    ):
        """fetcher(symbol, interval) -> DataFrame. If you pass `now` to
        analyze(), it is called as fetcher(symbol, interval, end=now)."""
        self.settings = settings or AnalyzerSettings()
        self._fetcher = fetcher

    def analyze(self, symbol: str, now: pd.Timestamp | None = None) -> AnalysisResult:
        fetcher = self._fetcher
        if fetcher is None:
            from alaDataManager import fetch_stock_data  # lazy: keeps Alpaca optional
            fetcher = fetch_stock_data
        kwargs = {} if now is None else {"end": now}
        return self.analyze_frame(symbol, fetcher(symbol, self.settings.base_rule, **kwargs), now)

    def analyze_frame(
        self, symbol: str, data_base: pd.DataFrame, now: pd.Timestamp | None = None
    ) -> AnalysisResult:
        s = self.settings
        n = 0 if data_base is None else len(data_base)
        if n < s.min_bars:
            return AnalysisResult(symbol, reason=f"insufficient data ({n}/{s.min_bars} bars)")

        data_base = drop_incomplete_last_candle(data_base, s.base_rule, now)
        higher = resample_many(data_base, s.timeframes, s.base_rule, drop_incomplete=True)

        frames = {s.base_rule: self._prepare(data_base, s.base_rule)}
        for rule, df in higher.items():
            frames[rule] = self._prepare(df, rule) if not df.empty else df

        result = AnalysisResult(symbol, frames, ema_cols=s.ema_cols)
        reasons = []
        for name in s.indicators:
            signal, why = self._evaluate(name, frames, now)
            if signal is not None:
                result.signals.append(signal)
            else:
                reasons.append((name, why))

        if not result.signals:
            # One indicator: the plain reason. Several: "macd: ...; rsi: ...".
            result.reason = (reasons[0][1] if len(reasons) == 1
                             else "; ".join(f"{name}: {why}" for name, why in reasons))
        return result

    def _evaluate(
        self, name: str, frames: dict[str, pd.DataFrame], now: pd.Timestamp | None
    ) -> tuple[Signal | None, str]:
        """Check one indicator on the prepared frames: (Signal, "") if it
        fires, else (None, reason)."""
        s = self.settings
        trend_col, cross_col = TREND_COLUMNS[name]
        label = name.upper()

        last = frames[s.base_rule].iloc[-1]
        direction = trend_flip(last, trend_col, cross_col)

        if direction is None:
            return None, f"no {s.base_rule} {label} flip on latest bar"
        if not is_signal_fresh(last.name, s.base_rule, s.max_signal_age_min, now):
            return None, "flip rejected: stale"

        if s.ema_filter:
            fast_col, slow_col = s.ema_cols
            fast, slow = last[fast_col], last[slow_col]
            if not (fast > slow if direction == "Up" else fast < slow):
                return None, f"{direction} flip rejected: {fast_col} {fast} vs {slow_col} {slow}"

        for rule in s.confirm_rules:
            df = frames[rule]
            if df.empty:
                return None, f"flip rejected: no {rule} data"
            trend = df[trend_col].iloc[-1]
            if trend not in s.htf_confirm[direction]:
                return None, f"{direction} flip rejected: {rule} {label} is {trend}"

        htf_rows = {r: frames[r].iloc[-1] for r in s.timeframes if not frames[r].empty}
        return Signal(name, direction, last, htf_rows), ""

    def _prepare(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        s = self.settings
        out = df
        for name in s.indicators:                      # only the enabled indicators
            out = INDICATORS[name](out, **s.params_for(name))
        if rule == s.base_rule:
            out = add_ema(out, s.ema_periods)
        specs = list(s.extra_indicators.get("*", [])) + list(s.extra_indicators.get(rule, []))
        if specs:
            out = apply_indicators(out, specs)
        return out
