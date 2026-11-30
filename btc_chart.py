"""
BTC chart: 1h on the left (40% width), 3m on the right (60% width). Saved as a PNG.
Both charts show the "Sessie H/L v7" lines (Tokyo / London / New York and previous-day high / low).

  python btc_chart.py                              # last candle in data/BTC-USDT-SWAP_3m.csv
  python btc_chart.py --end "2026-11-27 16:00"     # up to a given time (UTC)
  python btc_chart.py --days 10 --hours 8 --out results/btc.png
  python btc_chart.py --live                       # fetch the latest candles from OKX first
  python btc_chart.py --live --end "2026-03-12 14:30"   # fetch just the days needed for that moment
"""
import argparse
from pathlib import Path

import pandas as pd

from session_report import plot_btc_view
from session_tools import add_indicators, load_3m


def live_3m(days: int, end=None) -> pd.DataFrame:
    import ccxt
    from market_data import fetch_candles
    okx = ccxt.okx({"enableRateLimit": True})
    end = pd.Timestamp.now(tz="UTC") if end is None else end
    since = end - pd.Timedelta(days=days)
    df = fetch_candles(okx, "BTC/USDT:USDT", "3m", int(since.timestamp() * 1000), until_ms=int(end.timestamp() * 1000))
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC").as_unit("ns")
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/BTC-USDT-SWAP_3m.csv")
    ap.add_argument("--live", action="store_true", help="download recent candles from OKX instead of --data")
    ap.add_argument("--end", default=None, help="chart time, UTC: the last candle shown closes then (default: now)")
    ap.add_argument("--days", type=int, default=7, help="days on the 1h chart")
    ap.add_argument("--hours", type=int, default=12, help="hours on the 3m chart")
    ap.add_argument("--no-session-hl", action="store_true", help="hide the Sessie H/L lines")
    ap.add_argument("--out", default="results/btc_chart.png")
    args = ap.parse_args()

    # 14 extra days so the SMA 336h is filled on the whole 1h chart
    end = pd.Timestamp(args.end, tz="UTC") if args.end else None
    df = live_3m(args.days + 15, end) if args.live else load_3m(args.data)
    if end is not None:
        df = df.loc[:end - pd.Timedelta("3min")]          # last candle shown closes at --end
    df = add_indicators(df.loc[df.index[-1] - pd.Timedelta(days=args.days + 15):])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_btc_view(df, out, h1_days=args.days, m3_hours=args.hours, show_session_hl=not args.no_session_hl)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
