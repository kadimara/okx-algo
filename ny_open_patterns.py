"""
How the New York open moves: first move, liquidity sweep, continuation.

Per weekday, from the 09:30 New York open until `until` (New York time), on 3m candles:
  1. First move: the first candle that trades `k_pct` % above the open (up first) or below it (down first).
     Both in the same candle = "unclear"; neither before `until` = "no move".
  2. Sweep: after an up-first move, a candle trades below the session low (the lowest low since 09:30
     up to that point). After a down-first move: above the session high.
  3. Continuation: after the sweep, price trades above the high of the first move (up first) or below its
     low (down first).

Categories:
  up-sweep-up       up first, swept the low, then a new high       (down-sweep-down mirrored)
  up-sweep          up first, swept the low, no new high by `until` (a reversal)
  up only           up first, never swept the low                   (a trend day)

  python ny_open_patterns.py                                   # data/ files, 0.1 / 0.2 / 0.3 %, until 12:00 and 16:00
"""
import argparse

import numpy as np
import pandas as pd


def classify_day(day: pd.DataFrame, k_pct: float) -> dict:
    """day: the 3m candles from 09:30 NY up to the window end."""
    if day.empty:
        return {"pattern": "no data"}
    o0 = day["open"].iloc[0]
    hi, lo = day["high"].to_numpy(), day["low"].to_numpy()
    t = day.index
    up_lvl, dn_lvl = o0 * (1 + k_pct / 100), o0 * (1 - k_pct / 100)
    first = None
    for i in range(len(day)):
        u, d = hi[i] >= up_lvl, lo[i] <= dn_lvl
        if u and d:
            return {"pattern": "unclear"}
        if u or d:
            first, i0 = ("up" if u else "down"), i
            break
    if first is None:
        return {"pattern": "no move"}
    up = first == "up"
    # session extreme on the other side, as it stood when the first move happened
    other = lo[:i0 + 1].min() if up else hi[:i0 + 1].max()
    ext = hi[i0] if up else lo[i0]               # the first move's extreme, until the sweep
    sweep = None
    for i in range(i0 + 1, len(day)):
        if (lo[i] < other) if up else (hi[i] > other):
            sweep = i
            break
        ext = max(ext, hi[i]) if up else min(ext, lo[i])
    out = {"first": first, "first_time": t[i0], "first_ext": ext, "swept_level": other}
    if sweep is None:
        return {**out, "pattern": f"{first} only"}
    # on the sweep candle itself the order of high and low is unknown: continuation counts from the next one
    cont = next((i for i in range(sweep + 1, len(day)) if ((hi[i] > ext) if up else (lo[i] < ext))), None)
    out.update(sweep_time=t[sweep], sweep_depth_pct=abs((lo[sweep] if up else hi[sweep]) / other - 1) * 100)
    if cont is None:
        return {**out, "pattern": f"{first}-sweep"}
    return {**out, "pattern": f"{first}-sweep-{first}", "cont_time": t[cont]}


def ny_open_patterns(df: pd.DataFrame, k_pct: float = 0.2, until: str = "12:00") -> pd.DataFrame:
    rows = []
    ny = df.index.tz_convert("America/New_York")
    for d in sorted({x.date() for x in ny}):
        if d.weekday() >= 5:
            continue
        a = pd.Timestamp(f"{d} 09:30", tz="America/New_York").tz_convert("UTC")
        b = pd.Timestamp(f"{d} {until}", tz="America/New_York").tz_convert("UTC")
        day = df.loc[a:b - pd.Timedelta("1ns")]
        if len(day) < 10:
            continue
        rows.append({"date": d, **classify_day(day, k_pct)})
    return pd.DataFrame(rows)


ORDER = ["up-sweep-up", "up-sweep", "up only", "down-sweep-down", "down-sweep", "down only", "no move", "unclear"]


def summary(p: pd.DataFrame) -> pd.DataFrame:
    n = len(p)
    c = p.pattern.value_counts().reindex(ORDER, fill_value=0)
    s = pd.DataFrame({"days": c, "share%": (100 * c / n).round(1)})
    return s


def main():
    from session_tools import load_3m
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/BTC-USDT-SWAP_3m_2024-2025.csv", "data/BTC-USDT-SWAP_3m.csv"])
    ap.add_argument("--since", default="2024-01-01")
    args = ap.parse_args()
    df = pd.concat([load_3m(p) for p in args.data])
    df = df[~df.index.duplicated()].sort_index().loc[args.since:]
    for until in ("12:00", "16:00"):
        for k in (0.1, 0.2, 0.3):
            p = ny_open_patterns(df, k, until)
            s = summary(p)
            up_sw = s.at["up-sweep-up", "days"] + s.at["up-sweep", "days"]
            dn_sw = s.at["down-sweep-down", "days"] + s.at["down-sweep", "days"]
            print(f"\n=== 09:30-{until} NY, first move {k}% from the open: {len(p)} days ===")
            print(s.to_string())
            print(f"after up first + sweep of the low:   new high {s.at['up-sweep-up', 'days']}/{up_sw}"
                  f" = {100 * s.at['up-sweep-up', 'days'] / max(up_sw, 1):.0f}%")
            print(f"after down first + sweep of the high: new low  {s.at['down-sweep-down', 'days']}/{dn_sw}"
                  f" = {100 * s.at['down-sweep-down', 'days'] / max(dn_sw, 1):.0f}%")


if __name__ == "__main__":
    main()
