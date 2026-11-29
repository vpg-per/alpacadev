"""Pure `DataFrame -> DataFrame` indicators (no I/O, no config, no mutation
of the input). Add a new one by decorating it with @register_indicator; it
can then be enabled via config.EXTRA_INDICATORS or apply_indicators().

Conventions: each function takes a frame with open/high/low/close[/volume],
returns a copy with new columns appended.

Trend indicators (MACD, RSI) additionally declare which two columns carry
their Up/Down/Neutral label and its change (+1/0/-1), via
register_indicator(name, trend_col=..., cross_col=...). Those declarations
live in TREND_COLUMNS, and the analyzer (dataAnalyzer.py) can use any
indicator listed there as an alert signal -- see config.SIGNAL_INDICATORS.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

INDICATORS: dict[str, Callable[..., pd.DataFrame]] = {}
TREND_COLUMNS: dict[str, tuple[str, str]] = {}   # name -> (trend_col, cross_col)

_RANK = {"Down": -1, "Neutral": 0, "Up": 1}


def register_indicator(name: str, trend_col: str | None = None, cross_col: str | None = None):
    """Register `fn` under `name`. Pass trend_col/cross_col (both) when the
    indicator produces an Up/Down/Neutral label column plus its change column,
    which makes it usable as an alert signal."""
    if bool(trend_col) != bool(cross_col):
        raise ValueError("trend_col and cross_col must be given together")

    def deco(fn):
        INDICATORS[name] = fn
        if trend_col:
            TREND_COLUMNS[name] = (trend_col, cross_col)
        return fn
    return deco


def apply_indicators(df: pd.DataFrame, specs: Iterable) -> pd.DataFrame:
    """Apply a list of indicators. Each spec is "name" or ("name", {params})."""
    out = df
    for spec in specs:
        name, params = (spec, {}) if isinstance(spec, str) else (spec[0], spec[1] or {})
        if name not in INDICATORS:
            raise KeyError(f"Unknown indicator '{name}'. Registered: {sorted(INDICATORS)}")
        out = INDICATORS[name](out, **params)
    return out


def trend_cross(trend: pd.Series) -> pd.Series:
    """+1 when a Down/Neutral/Up label ranks higher than the previous bar,
    -1 when lower, else 0."""
    rank = trend.map(_RANK)
    delta = rank - rank.shift(1)
    return pd.Series(
        np.select([delta > 0, delta < 0], [1, -1], default=0), index=trend.index
    ).astype("int8")


@register_indicator("macd", trend_col="MACDTrend", cross_col="macdtrend_cross")
def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    price_col: str = "close",
    keep_lines: bool = False,
) -> pd.DataFrame:
    """Adds MACDTrend (Up / Down / Neutral) and macdtrend_cross (-1/0/1).
    Up = MACD above signal AND above zero; Down = below both; else Neutral.
    keep_lines=True also keeps macd, msignal, histogram."""
    out = df.copy()
    px = out[price_col].astype("float64")
    macd_line = px.ewm(span=fast, adjust=False).mean() - px.ewm(span=slow, adjust=False).mean()
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()

    up = (macd_line > sig_line) & (macd_line > 0)
    down = (macd_line < sig_line) & (macd_line < 0)
    out["MACDTrend"] = pd.Series(
        np.select([up, down], ["Up", "Down"], default="Neutral"), index=out.index
    )
    out["macdtrend_cross"] = trend_cross(out["MACDTrend"])

    if keep_lines:
        out["macd"] = macd_line.round(4)
        out["msignal"] = sig_line.round(4)
        out["histogram"] = (macd_line - sig_line).round(4)
    return out


@register_indicator("ema")
def add_ema(
    df: pd.DataFrame, periods: Iterable[int] = (9, 21), price_col: str = "close"
) -> pd.DataFrame:
    """Adds ema_<period> for each period."""
    out = df.copy()
    px = out[price_col].astype("float64")
    for p in periods:
        out[f"ema_{p}"] = px.ewm(span=p, adjust=False).mean().round(2)
    return out


@register_indicator("vwap")
def add_vwap(df: pd.DataFrame, session_start_hour: int = 4) -> pd.DataFrame:
    """Adds session-anchored `vwap` (typical price * volume). The accumulator
    resets at `session_start_hour` (US/Eastern index): 4 = pre-market open,
    9 would anchor to roughly the regular session, 20 to the overnight open.
    Requires a `volume` column."""
    if "volume" not in df.columns:
        raise ValueError("vwap needs a 'volume' column")
    out = df.copy()
    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    vol = out["volume"].astype("float64")
    session = (out.index - pd.Timedelta(hours=session_start_hour)).normalize()
    cum_pv = (typical * vol).groupby(session).cumsum()
    cum_v = vol.groupby(session).cumsum()
    out["vwap"] = (cum_pv / cum_v.replace(0, np.nan)).round(2)
    return out


@register_indicator("rsi", trend_col="RSITrend", cross_col="rsitrend_cross")
def add_rsi(
    df: pd.DataFrame,
    period: int = 14,
    signal: int = 9,
    midline: float = 50.0,
    price_col: str = "close",
    keep_lines: bool = False,
) -> pd.DataFrame:
    """Adds RSITrend (Up / Down / Neutral) and rsitrend_cross (-1/0/1), the
    same pattern as add_macd. RSI is Wilder's (smoothing alpha = 1/period).
    Up = RSI above its signal line (EMA of RSI, `signal` bars) AND above
    `midline`; Down = below both; else Neutral. The first `period` bars have
    no RSI yet and are labelled Neutral.
    keep_lines=True also keeps rsi and rsignal."""
    out = df.copy()
    px = out[price_col].astype("float64")
    delta = px.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rsi_line = 100 - 100 / (1 + gain / loss)          # loss == 0 -> 100
    rsi_line = rsi_line.mask((gain == 0) & (loss == 0), 50.0)   # perfectly flat -> 50
    sig_line = rsi_line.ewm(span=signal, adjust=False).mean()

    up = (rsi_line > sig_line) & (rsi_line > midline)
    down = (rsi_line < sig_line) & (rsi_line < midline)
    out["RSITrend"] = pd.Series(
        np.select([up, down], ["Up", "Down"], default="Neutral"), index=out.index
    )
    out["rsitrend_cross"] = trend_cross(out["RSITrend"])

    if keep_lines:
        out["rsi"] = rsi_line.round(2)
        out["rsignal"] = sig_line.round(2)
    return out
