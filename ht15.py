"""15-minute MACD flip alerts, STATELESS (observation phase). Run every 15 min.

    python ht15.py --dry-run                      # log only: no Telegram
    python ht15.py                                # sends Telegram, NO de-duplication
    python ht15.py SPY IWM --tail 5               # explicit symbols
    python ht15.py SPY QQQ ES=F NQ=F              # stocks (Alpaca) + futures (Yahoo)
    python ht15.py SPY --end "2026-11-13 11:45"   # replay as of a past time (implies --dry-run)

Rules (same engine as main.py, with 15min as the signal timeframe), for each
indicator X in SIGNAL_INDICATORS ("macd", "rsi"), checked independently:
  Bullish: 15m X trend changed from Down/Neutral to Up, AND 15m EMA9 > EMA21,
           AND 30m X trend is Up or Neutral.
  Bearish: 15m X trend changed from Up/Neutral to Down, AND 15m EMA9 < EMA21,
           AND 30m X trend is Down or Neutral.
An indicator that is not listed is not computed or checked. If two fire on the
same bar, the message has one line for each.
The flip bar must have closed within MAX_SIGNAL_AGE_MIN minutes.

Symbols: anything ending in "=F" (Yahoo futures format: ES=F, NQ=F, GC=F, CL=F,
YM=F, ...) is fetched from Yahoo (5m bars -> 15m/30m, same closed-bar rules as
stocks). Every other symbol is fetched from Alpaca as before. Alpaca keys are only needed when at least one
stock symbol is requested.

No level alerts, no alert state (stateStore is not used), so a flip seen by two
consecutive runs can alert twice.
"""
import logging
import sys
from datetime import timedelta

import pandas as pd

import config
from alertManager import AlertManager
from barUtils import drop_incomplete_last_candle, resample_bars
from dataAnalyzer import AnalyzerSettings, SignalAnalyzer
from main import LABEL, MARK, combine_messages, parse_args, print_tail

log = logging.getLogger("ht15")

SIGNAL_RULE = "15min"
CONFIRM_RULE = "30min"
MAX_SIGNAL_AGE_MIN = 20      # tune after observing the logged ages
SIGNAL_INDICATORS = ["macd"]  # ["rsi"] or ["macd", "rsi"]; independent of config.SIGNAL_INDICATORS


def is_futures(sym: str) -> bool:
    """Yahoo futures symbols end in '=F' (ES=F, NQ=F, GC=F, ...)."""
    return sym.endswith("=F")


def fetch_futures(sym: str, interval: str, end=None) -> pd.DataFrame:
    """Closed bars for a futures symbol from Yahoo 5m bars, resampled to
    `interval` with the same rules as stocks (forming 5m bar dropped, last
    bucket kept only if the data reaches its end). `end` = optional tz-aware
    "as of" time for replays."""
    from alaDataManager import download_stock_data, now_eastern
    end_et = pd.Timestamp(end).tz_convert(config.EASTERN) if end is not None else pd.Timestamp(now_eastern())
    yahoo_sym = sym                     # already in Yahoo format, e.g. ES=F
    df = download_stock_data(yahoo_sym, end_et - timedelta(days=config.LOOKBACK_DAYS),
                             end_et, interval="5m")
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo data for {yahoo_sym}")
    df = df.loc[df.index <= end_et]
    df = drop_incomplete_last_candle(df, config.BASE_RULE, end_et)
    if df.empty:
        raise RuntimeError(f"No closed Yahoo bars for {yahoo_sym}")
    df = df.copy()
    df["symbol"] = sym
    if interval == config.BASE_RULE:
        df["interval"] = interval
        return df
    return resample_bars(df, interval, config.BASE_RULE, drop_incomplete=True)


def default_analyzer15() -> SignalAnalyzer:
    """Analyzer: futures -> Yahoo, everything else -> Alpaca (ONE shared client,
    created on first stock symbol). 15min is the analyzer's base timeframe;
    30min is the confirmation."""
    from alaDataManager import fetch_stock_data, get_client
    settings = AnalyzerSettings(
        base_rule=SIGNAL_RULE,
        timeframes=[],
        confirm_rules=[],
        max_signal_age_min=MAX_SIGNAL_AGE_MIN,
        indicators=SIGNAL_INDICATORS,
    )
    client_box = []          # lazy: futures-only runs don't need Alpaca keys

    def fetcher(sym, interval, end=None):
        if is_futures(sym):
            return fetch_futures(sym, interval, end)
        if not client_box:
            client_box.append(get_client())
        return fetch_stock_data(sym, interval, client=client_box[0], end=end)

    return SignalAnalyzer(settings, fetcher=fetcher)


def build_message15(result, sig) -> str:
    """'SPY 15min MACD Bullish (11:30) close 750.44' (or RSI ...), one per signal."""
    ts = pd.Timestamp(sig.row.name)
    return (f"{MARK[sig.direction]} {result.symbol} {SIGNAL_RULE} {sig.indicator.upper()} "
            f"{LABEL[sig.direction]} ({ts:%H:%M}) close {sig.row['close']}")


def main(argv=None, analyzer: SignalAnalyzer | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)                      # reused from main.py; --no-levels is ignored
    log.info("Symbols: %s", ", ".join(args.symbols))
    if args.end is not None:
        log.info("DEBUG as-of %s -- dry run: no alerts", f"{args.end:%Y-%m-%d %H:%M %Z}")

    analyzer = analyzer or default_analyzer15()
    failures, blocks = 0, []

    for sym in args.symbols:
        try:
            result = analyzer.analyze(sym, now=args.end)
        except Exception:
            failures += 1
            log.exception("Analysis failed for %s", sym)
            continue

        print_tail(result, args.tail, args.tail_tf)

        if not result.has_signal:
            log.info("No alert for %s: %s", sym, result.reason)
            continue
        for sig in result.signals:                # one line per indicator that fired
            msg = build_message15(result, sig)
            log.info("%s%s", "[dry-run, would alert] " if args.dry_run else "", msg)
            blocks.append(msg)

    # ONE Telegram message for the whole run (not sent in a dry run).
    if blocks and not args.dry_run:
        try:
            AlertManager().send_chart_alert(combine_messages(blocks))
        except Exception:
            failures += 1
            log.exception("Alert delivery failed")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
