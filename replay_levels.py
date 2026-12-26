"""Replay the LEVEL alerts over historical bars and print the messages that would
have been sent. Nothing goes to Telegram and no saved alert state is read or
written.

    python replay_levels.py                                  # config.LEVEL_SYMBOLS, today
    python replay_levels.py SPY --date 2026-12-23            # one day
    python replay_levels.py SPY GLD --date 2026-12-23 --days 5
    python replay_levels.py SPY --days 5 --no-macd-filter    # see what the MACD filter removes

It steps through every closed config.LEVEL_RULE bar, giving the live functions
only the data available at that moment, and keeps the alert state in memory, so
once-per-day limits and follow-ups (retest, failed break) behave as in main.py.

Differences from live: Alpaca bars only (no Yahoo patch), every run happens on
time (--delay-min after the bar closes), and overnight data is never late.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

import pandas as pd

import config
from dataAnalyzer import SignalAnalyzer
from levelAlerts import LevelAlertSettings, check_levels, format_events
from main import filter_events_by_macd, levels_for
from replay import load_bars


def replay_symbol(df: pd.DataFrame, symbol: str, dates: set, delay_min: float = 1,
                  macd_filter: bool = True) -> tuple[list[tuple], int]:
    """([(run time, message)], number of events the MACD filter removed)."""
    settings = LevelAlertSettings(enabled=True)
    analyzer = SignalAnalyzer()
    base_step = pd.Timedelta(config.BASE_RULE)
    level_step = pd.Timedelta(settings.base_rule)
    lookback = pd.Timedelta(days=config.LOOKBACK_DAYS)
    # one run shortly after each level bar of the replay days closes
    runs = sorted({ts.floor(settings.base_rule) + level_step + pd.Timedelta(minutes=delay_min)
                   for ts in df.index if ts.date() in dates})

    state, messages, dropped = None, [], 0
    for now in runs:
        sub = df.loc[(df.index >= now - lookback) & ((df.index + base_step) <= now)]
        result = analyzer.analyze_frame(symbol, sub, now)
        if not result.frames:                      # not enough warm-up bars
            continue
        sr = levels_for(result, now)
        if sr is None:
            continue
        frame = result.frames[settings.base_rule]
        events, state = check_levels(symbol, frame, sr, now, state, settings)
        if macd_filter:
            kept = filter_events_by_macd(events, frame)
            dropped += len(events) - len(kept)
            events = kept
        if events:
            messages.append((now, format_events(symbol, events)))
    return messages, dropped


def main(argv=None, loader=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Replay level alerts over historical bars.")
    p.add_argument("symbols", nargs="*", help="default: config.LEVEL_SYMBOLS")
    p.add_argument("--date", default=None, help="last replay day, YYYY-MM-DD ET (default: today)")
    p.add_argument("--days", type=int, default=1, help="trading days to replay (default 1)")
    p.add_argument("--delay-min", type=float, default=1.0,
                   help="minutes after a bar closes that the job runs (default 1)")
    p.add_argument("--no-macd-filter", action="store_true", help="show alerts without the MACD filter")
    args = p.parse_args(argv)
    if args.days < 1:
        p.error("--days must be at least 1")

    symbols = [s.strip().upper() for tok in args.symbols for s in tok.split(",") if s.strip()]
    symbols = list(dict.fromkeys(symbols)) or list(config.LEVEL_SYMBOLS)
    date = (pd.Timestamp(args.date).date() if args.date
            else datetime.now(config.EASTERN).date())
    if loader is None:
        from alaDataManager import get_client
        client = get_client()
        loader = lambda sym: load_bars(sym, date, args.days, client)

    failures = 0
    for sym in symbols:
        try:
            df = loader(sym)
            dates = sorted({ts.date() for ts in df.index if ts.date() <= date})[-args.days:]
            if not dates:
                print(f"\n{sym}: no bars on or before {date}")
                continue
            messages, dropped = replay_symbol(df, sym, set(dates), args.delay_min,
                                              not args.no_macd_filter)
        except Exception:
            failures += 1
            logging.exception("Replay failed for %s", sym)
            continue

        print(f"\n{'=' * 78}\n{sym} | level alerts | {dates[0]} .. {dates[-1]}\n{'=' * 78}")
        count = 0
        for now, text in messages:
            for line in text.splitlines():
                print(f"run {now:%m-%d %H:%M}  {line}")
                count += 1
        print(f"\n{count} alert lines ({count / len(dates):.1f}/day); "
              f"{dropped} level events removed by the MACD filter")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
