"""
Example trades with the higher-timeframe picture: 3m trade + the 1h chart (with the S1 trend line) of the last 7 days, left 40% / right 60%.

  python plot_session_examples.py                 # S1, 6 examples (2 targets, 2 stops, 2 other)
  python plot_session_examples.py --strategy s2 --per-reason 1
Saved in results/session_examples/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from session_backtester import SessionBacktester
from session_report import plot_trade_htf
from session_tools import CET, add_indicators, load_3m, load_calendar
from strategies.london_orb import LondonORB
from strategies.ny_sweep import NYSweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["s1", "s2"], default="s1")
    ap.add_argument("--per-reason", type=int, default=2, help="examples per group (target / stop / other)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--data", default="data/BTC-USDT-SWAP_3m.csv")
    args = ap.parse_args()

    df = add_indicators(load_3m(args.data))
    strat = (LondonORB if args.strategy == "s1" else NYSweep)(calendar=load_calendar())
    sig = strat.analyze(df)
    t = SessionBacktester(df, sig).run()["trades"]
    out = Path("results/session_examples")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    by_time = sig.set_index("signal_time")
    for group in (("target",), ("stop",), ("break-even", "time")):
        pool = t[t["reason"].isin(group)]
        for i in rng.choice(len(pool), min(args.per_reason, len(pool)), replace=False):
            tr = pool.iloc[int(i)]
            when = pd.Timestamp(tr["entry_time"]).tz_convert(CET)
            path = out / f"{args.strategy}_{when:%Y-%m-%d}_{tr['reason']}.png"
            plot_trade_htf(df, by_time.loc[tr["signal_time"]].to_dict(), tr.to_dict(), path,
                           f"{strat.describe()} | {when:%a %Y-%m-%d %H:%M} CET",
                           trend_col=getattr(strat.p, "trend", "sma_h"))
            print(path)


if __name__ == "__main__":
    main()
