"""
Download OKX perpetual candles into data/<INSTRUMENT>_<timeframe>.csv (time, open, high, low, close, volume).
An existing file is extended from its last candle, so re-running only fetches what is new.

  python download_data.py                                  # BTC perp, 3m, from 2024-01-01
  python download_data.py --since 2020-01-01               # go further back (rebuilds the file)
  python download_data.py --coin ETH --timeframe 15m
"""
import argparse
from pathlib import Path

import ccxt
import pandas as pd

from market_data import fetch_candles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coin", default="BTC")
    ap.add_argument("--timeframe", default="3m")
    ap.add_argument("--since", default="2024-01-01", help="UTC date to start from (if no file yet, or earlier)")
    args = ap.parse_args()

    path = Path("data") / f"{args.coin}-USDT-SWAP_{args.timeframe}.csv"
    path.parent.mkdir(exist_ok=True)
    since = pd.Timestamp(args.since, tz="UTC")
    old = None
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        old.index = pd.DatetimeIndex(old.index).tz_convert("UTC")
        if old.index[0] <= since:                     # extend forward only
            since = old.index[-1]
        else:
            old = None                                # asked for earlier data: rebuild
    okx = ccxt.okx({"enableRateLimit": True})        # public data, no keys needed
    print(f"Downloading {args.coin}/USDT perp {args.timeframe} candles from {since:%Y-%m-%d %H:%M} UTC ...")
    new = fetch_candles(okx, f"{args.coin}/USDT:USDT", args.timeframe, int(since.timestamp() * 1000), verbose=True)
    df = new if old is None else pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    df.index.name = "time"
    df.to_csv(path)
    print(f"Saved {len(df):,} candles ({df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}) to {path}")


if __name__ == "__main__":
    main()
