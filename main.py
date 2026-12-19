"""
Run with:
    python main.py                          # watchlist from config.SYMBOLS, live
    python main.py SPY GLD IWM               # explicit symbols (space and/or comma separated)
    python main.py SPY --tail 25            # also print last 25 candles per timeframe
    python main.py SPY --end "2026-11-13 11:45"      # debug: data as of 11/13 11:45 AM ET
    python main.py SPY --end "11/13/2026 11:45 AM"   # same, US format
    python main.py --dry-run                # analyze/print only: no alert, no state
    python main.py IWM,QQQ --level-symbols SPY	# None, since SPY and GLD aren't in this run

--end is for debugging: times are US/Eastern, the analysis sees only bars
closed by then, and no alert is sent and no state is written.

Levels (levels.py) are attached to every alert, gated by the run time (ET):
  * before 09:30 -> PDH PDL PDC only (pre-market levels don't exist yet)
  * from 09:30   -> pre-market high/low (PMH/PML) added
  * from 10:00   -> opening range high/low (ORH/ORL) added, but only once the
                    09:55 bar is in the data (otherwise ignored for that run)
  * from 10:30   -> regular-session day high/low (DH/DL, no pre-market) added
The nearest resistances (R1, R2, ...) above and supports (S1, S2, ...) below
the current price are shown, e.g.
  R1 711.72 (ORL) · R2 714.96 (PMH) · R3 715.75 (PDL+PDC) ‖ S1 692.15 (PML) · S2 686.75 (DL)
(2 per side before 10:00, 3 from 10:00). "[above all]" / "[below all]" is
prefixed when price is outside every named level.

Level-touch alerts (levelAlerts.py) use the 5m frame already fetched for the
MACD analysis -- no extra data requests. When a closed bar's price path touches
a level (PDH PDL PDC PMH PML ORH ORL; near-identical levels count as one) a line
is added to the alert. Use --no-levels to switch them off for a run.

Which indicators raise alerts is config.SIGNAL_INDICATORS (["macd"], ["rsi"] or
both). Each indicator is checked independently and gets its own alert line
(e.g. "SPY 5min RSI Bullish (11:40) close 750.44") and its own de-duplication
key (MACD keeps the plain symbol key; others use "SYM:rsi").

Fewer messages: everything found in a run goes out as ONE Telegram message,
with ONE block per symbol (MACD line, touch line, levels line). MACD alerts
are not time-limited (they also fire after 16:00 ET); level-touch alerts
cover the regular session only.
"""
import argparse
import logging
import sys
from dataclasses import replace

import pandas as pd

import config
from alertManager import AlertManager
from dataAnalyzer import AnalysisResult, Signal, SignalAnalyzer
from levelAlerts import LevelAlertSettings, check_levels, format_events
from levels import OPENING_RANGE_END, REGULAR_END, SupportResistance, build_levels, levels_summary
from stateStore import get_store

log = logging.getLogger("main")
LABEL = {"Up": "Bullish", "Down": "Bearish"}
MARK = {"Up": "🟢", "Down": "🔴"}


def parse_symbols(tokens) -> list[str]:
    """['SPY,GLD', 'iwm', 'SPY'] -> ['SPY', 'GLD', 'IWM'] (upper-cased, de-duplicated, order kept)."""
    symbols = []
    for token in tokens or []:
        for sym in token.split(","):
            sym = sym.strip().upper()
            if sym and sym not in symbols:
                symbols.append(sym)
    return symbols or list(config.SYMBOLS)


def parse_as_of(text: str) -> pd.Timestamp:
    """'2026-11-13 11:45' or '11/13/2026 11:45 AM' (US/Eastern unless an
    offset is given) -> tz-aware Eastern Timestamp. Future times are rejected."""
    try:
        ts = pd.Timestamp(text)
    except (ValueError, TypeError) as e:
        raise argparse.ArgumentTypeError(f"cannot parse date/time '{text}': {e}")
    ts = ts.tz_localize(config.EASTERN) if ts.tzinfo is None else ts.tz_convert(config.EASTERN)
    if ts > pd.Timestamp.now(tz=config.EASTERN):
        raise argparse.ArgumentTypeError(f"--end {ts:%Y-%m-%d %H:%M %Z} is in the future")
    return ts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MACD multi-timeframe alerts for one or more symbols.")
    parser.add_argument("symbols", nargs="*",
                        help="Symbols, space and/or comma separated (default: config.SYMBOLS)")
    parser.add_argument("--tail", type=int, default=5, metavar="N",
                        help="Print the last N candles per timeframe (e.g. 5 or 25; 0 = off). Default 5.")
    parser.add_argument("--tail-tf", default="", metavar="RULES",
                        help="Comma-separated timeframes to print, e.g. 5min,30min (default: all).")
    parser.add_argument("--end", type=parse_as_of, default=None, metavar="DATETIME",
                        help="Debug: analyze as of this US/Eastern date-time, e.g. \"2026-11-13 11:45\". "
                             "Implies --dry-run.")
    parser.add_argument("--no-levels", action="store_true",
                        help="Skip level-touch alerts (MACD alerts only).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Analyze and print, but don't send alerts or record state.")
    parser.add_argument("--level-symbols", default="", metavar="SYMS",
                        help="Comma-separated symbols to add to config.LEVEL_SYMBOLS "
                             "(default: add all the run's symbols).")
    args = parser.parse_args(argv)
    args.symbols = parse_symbols(args.symbols)
    extra = parse_symbols([args.level_symbols]) if args.level_symbols else args.symbols
    args.level_symbols = list(dict.fromkeys([*config.LEVEL_SYMBOLS, *extra]))  # no duplicates
    args.tail_tf = [t.strip() for t in args.tail_tf.split(",") if t.strip()]
    args.dry_run = args.dry_run or args.end is not None
    return args


# ---- console output ---------------------------------------------------------
def print_tail(result: AnalysisResult, n: int, rules: list[str] | None = None) -> None:
    """print() the last n candles (with indicator columns) of each timeframe."""
    if n <= 0:
        return
    for rule, df in result.frames.items():
        if rules and rule not in rules:
            continue
        if df.empty:
            print(f"\n[{result.symbol} {rule}] no data")
            continue
        cols = [c for c in df.columns if c not in ("symbol", "interval")]
        print(f"\n[{result.symbol} {rule}] last {min(n, len(df))} candles")
        print(df.tail(n).to_string(columns=cols))


# ---- alert de-duplication (one alert per symbol/bar/direction) -------------
# State is kept by stateStore.py (Postgres when DATABASE_URL is set, else a local file).

def state_key(symbol: str, indicator: str) -> str:
    """Key of the de-duplication entry. MACD keeps the plain symbol (so state
    saved before RSI existed still works); other indicators get "SYM:name"."""
    return symbol if indicator == "macd" else f"{symbol}:{indicator}"


def signal_key(result: AnalysisResult, sig: Signal | None = None) -> str:
    sig = sig or result.signals[0]
    return f"{pd.Timestamp(sig.row.name).isoformat()}|{sig.direction}"


def levels_for(result: AnalysisResult, now: pd.Timestamp) -> SupportResistance | None:
    """S/R levels for the session `now` falls in, built from the 5m frame.

    Time gates (levels.py): pre-market levels only from 09:30 ET, opening
    range (09:30-10:00) only from 10:00 and once the 09:55 bar is present,
    regular-session day extremes only from 10:30. Returns None (and logs) if
    levels can't be built -- the alert still goes out, just without levels.
    """
    base = result.frames.get(config.BASE_RULE)
    if base is None or base.empty:
        return None
    try:
        sr = build_levels(base, now.date(), now)
    except Exception as e:
        log.warning("Levels unavailable for %s: %s", result.symbol, e)
        return None
    if sr.opening_range is None and OPENING_RANGE_END <= now.time() < REGULAR_END:
        log.info("%s: opening range not complete yet (09:55 bar missing); ORH/ORL ignored this run",
                 result.symbol)
    return sr


def levels_text(sr: SupportResistance, price: float) -> str:
    """'R1 .. · R2 .. ‖ S1 .. · S2 ..' for the Telegram message; '' if empty.
    Prefixed '[above all] ' / '[below all] ' when price is beyond every level."""
    info = levels_summary(sr, price,2)
    if info["text"] == "-":
        return ""
    tag = "[above all] " if info["above_all"] else "[below all] " if info["below_all"] else ""
    return tag + info["text"]


def build_message(result: AnalysisResult, sig: Signal | None = None) -> str:
    """One line: 'SPY 5min MACD Bullish (11:40) close 750.44' (or RSI ...)."""
    sig = sig or result.signals[0]
    ts = pd.Timestamp(sig.row.name)
    base = next(iter(result.frames))
    return (f"{MARK[sig.direction]} {result.symbol} {base} {sig.indicator.upper()} "
            f"{LABEL[sig.direction]} ({ts:%H:%M}) close {sig.row['close']}")


def filter_rejections_by_macd(events: list, base: pd.DataFrame) -> list:
    """Apply the 5m MACD trend (on the bar that touched the level) to REJECTION
    alerts only; BREAK and the other outcomes pass through untouched.
      MACD Up      -> drop red (close below the level) rejections, keep green
      MACD Down    -> drop green (close above the level) rejections, keep red
      MACD Neutral -> keep, shown with a white circle
    No MACD column on the frame (e.g. SIGNAL_INDICATORS = ["rsi"]): no filtering."""
    if not events or base is None or "MACDTrend" not in base.columns:
        return events
    kept = []
    for e in events:
        trend = base["MACDTrend"].get(e.bar_time)
        if e.outcome != "REJECTION" or trend is None:
            kept.append(e)
            continue
        green = e.close > e.value
        if (trend == "Up" and not green) or (trend == "Down" and green):
            log.info("Dropped %s %s REJECTION %s (%s): 5m MACD is %s",
                     e.symbol, "green" if green else "red", e.level, f"{e.bar_time:%H:%M}", trend)
            continue
        kept.append(replace(e, trend=trend))
    return kept


def combine_messages(blocks: list[str]) -> str:
    """ONE Telegram message for the whole run: one block per symbol, blank
    line between blocks, no header."""
    return "\n\n".join(blocks)


def default_analyzer() -> SignalAnalyzer:
    """Analyzer wired to Alpaca/Yahoo with ONE shared client for all symbols."""
    from alaDataManager import fetch_stock_data, get_client
    client = get_client()
    return SignalAnalyzer(
        fetcher=lambda sym, interval, end=None: fetch_stock_data(sym, interval, client=client, end=end)
    )


def main(argv=None, analyzer: SignalAnalyzer | None = None, now: pd.Timestamp | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    log.info("Symbols: %s", ", ".join(args.symbols))
    if args.end is not None:
        log.info("DEBUG as-of %s -- dry run: no alerts, no state", f"{args.end:%Y-%m-%d %H:%M %Z}")

    analyzer = analyzer or default_analyzer()
    failures = 0

    # Alert state: not needed (and never touched) in a dry run / --end debug run.
    store, state = None, {}
    if not args.dry_run:
        try:
            store = get_store()
            state = store.load()
        except Exception:
            failures += 1
            log.exception("Could not load alert state; continuing with an empty state "
                          "(already-sent alerts may repeat)")
    alerts = {}         # symbol -> {"keys": {state key: bar key}, "signals": [lines], "touch", "levels"}
    level_updates = {}  # symbol -> new level state, committed only once the run succeeded
    level_settings = LevelAlertSettings(enabled=config.LEVEL_ALERTS_ENABLED and not args.no_levels)
    now = args.end or now or pd.Timestamp.now(tz=config.EASTERN)   # `now` arg: test hook

    for sym in args.symbols:
        try:
            result = analyzer.analyze(sym, now=args.end)
        except Exception:
            failures += 1
            log.exception("Analysis failed for %s", sym)
            continue

        print_tail(result, args.tail, args.tail_tf)

        # Levels as of this run's time (time-gated, see levels.py), relative to
        # the last closed bar's close. Logged for every symbol, alert or not.
        sr = levels_for(result, now)

        # Level-touch alerts on the SAME 5m frame (no extra requests). A dry run
        # ignores saved state so you can always see what would alert.
        touch_text = ""
        if level_settings.enabled and sr is not None:
            try:
                lvl_state = None if args.dry_run else state.get("_levels", {}).get(sym)
                events, level_updates[sym] = check_levels(
                    sym, result.frames[config.BASE_RULE], sr, now, lvl_state, level_settings)
                events = filter_rejections_by_macd(events, result.frames[config.BASE_RULE])
                touch_text = format_events(sym, events) if events else ""
            except Exception:
                log.exception("Level check failed for %s", sym)
            if not touch_text:
                log.info("No level touches for %s", sym)

        # Indicator alerts (any time of day, including after 16:00 ET): one line
        # per indicator that fired, de-duplicated per symbol AND indicator.
        sig_keys, sig_msgs = {}, []
        if not result.has_signal:
            log.info("No alert for %s: %s", sym, result.reason)
        else:
            for sig in result.signals:
                key, skey = signal_key(result, sig), state_key(sym, sig.indicator)
                if not args.dry_run and state.get(skey) == key:
                    log.info("Already alerted for %s %s (%s)", sym, sig.indicator, key)
                else:
                    sig_keys[skey] = key
                    sig_msgs.append(build_message(result, sig))

        levels_str = ""
        if sig_msgs and sr is not None and sym in config.LEVEL_SYMBOLS:
            base = result.frames[config.BASE_RULE]
            last_close = float(base["close"].iloc[-1])
            levels_str = levels_text(sr, last_close)
            log.info("%s (%.2f) %s", sym, last_close, levels_str or "no levels")

        if sig_msgs or touch_text:
            alerts[sym] = {"keys": sig_keys, "signals": sig_msgs, "touch": touch_text, "levels": levels_str}

    # ONE block per symbol (indicator lines, touch line, levels line), ONE
    # Telegram message for the whole run.
    blocks = []
    for sym, a in alerts.items():
        block = "\n".join(x for x in (*a["signals"], a["touch"], a["levels"]) if x)
        log.info("%s%s", "[dry-run, would alert] " if args.dry_run else "", block)
        blocks.append(block)

    sent_ok = True
    if blocks and not args.dry_run:
        try:
            AlertManager().send_chart_alert(combine_messages(blocks))
        except Exception:
            failures += 1
            sent_ok = False
            log.exception("Alert delivery failed; will retry on next run")
        else:
            for a in alerts.values():
                state.update(a["keys"])

    # Commit state only if delivery worked (or there was nothing to deliver),
    # so a failed send is retried on the next run.
    if store is not None and sent_ok and (alerts or level_updates):
        if level_updates:
            state.setdefault("_levels", {}).update(level_updates)
        try:
            store.save(state)
        except Exception:
            failures += 1
            log.exception("Could not save alert state; the next run may repeat these alerts")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
