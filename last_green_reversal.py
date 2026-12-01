"""
Last-green-candle reversal (longs), on 3m candles.

  1. Price makes a new low: lower than every low of the previous `lookback` candles (or lower than
     the low of a setup that is already being watched).
  2. G = the last green candle before that low, with at least `min_reds` red candles between G and
     the low candle. Dojis (open == close) are ignored everywhere: they are neither green nor red.
  3. Level = G's wick high (level="high") or the top of G's body (level="close").
  4. The cross: the first candle after the low that closes above the level.
  5. The next candle (dojis skipped) must be green and open and close above the level: that confirms
     the setup at its close. A red candle there kills the setup; a new low starts a new one.
  6. Order: buy limit at G's high / body top (close) / body middle (mid) / body bottom (open) / low,
     stop below the swing low (the lowest low between G and the cross), target `target_r` R.
     The order has no time limit. It is cancelled only when the next setup confirms (that one
     replaces it).

Decided at candle closes only: nothing uses a later candle.

  python last_green_reversal.py                     # backtest every level / entry / target on data/
  python last_green_reversal.py --since 2026-01-01
"""
import argparse

import numpy as np
import pandas as pd

ENTRIES = ("high", "close", "mid", "open", "low")
LEVELS = ("high", "close")


def _g_price(o, h, l, c, g, which):
    return {"high": h[g], "close": c[g], "open": o[g], "low": l[g], "mid": (o[g] + c[g]) / 2}[which]


def find_setups(df: pd.DataFrame, level: str = "high", lookback: int = 20, min_reds: int = 1) -> pd.DataFrame:
    """One row per confirmed setup: G, the swing low, the cross and the confirmation candle."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    green, red = c > o, c < o
    n = len(df)
    out = []
    state, g, low_i, lvl, cross_i = "seek", -1, -1, np.nan, -1

    def last_green_before(i):
        reds, k = 0, i - 1
        while k >= 0 and not green[k]:
            reds += red[k]
            k -= 1
        return (k, reds) if k >= 0 and reds >= min_reds else (-1, 0)

    for i in range(lookback, n):
        if state == "cross":                         # the candle after the cross decides
            if not green[i] and not red[i]:
                continue                             # doji: look at the next one
            if green[i] and o[i] > lvl and c[i] > lvl:
                out.append({"g_i": g, "low_i": low_i, "cross_i": cross_i, "confirm_i": i,
                            "level": lvl, "swing_low": l[low_i]})
            state = "seek"                           # confirmed or killed: wait for a new low
            continue
        new_low = (l[i] < l[i - lookback:i].min()) if state == "seek" else (l[i] < l[low_i])
        if new_low:
            gi, _ = last_green_before(i)
            if gi < 0:
                state = "seek"
                continue
            g, low_i, state = gi, i, "armed"
            lvl = h[g] if level == "high" else c[g]
            continue                                 # the low candle itself is never the cross
        if state == "armed" and c[i] > lvl:
            state, cross_i = "cross", i
    return pd.DataFrame(out)


class LastGreenReversal:
    def __init__(self, level: str = "high", entry: str = "open", target_r: float = 2.0, lookback: int = 20,
                 min_reds: int = 1, stop_buffer_pct: float = 0.01):
        assert level in LEVELS and entry in ENTRIES
        self.level, self.entry, self.target_r = level, entry, target_r
        self.lookback, self.min_reds, self.buffer = lookback, min_reds, stop_buffer_pct / 100
        self.name = f"LGR level={level} entry={entry} {target_r:g}R"

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        s = find_setups(df, self.level, self.lookback, self.min_reds)
        if s.empty:
            return s
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = df.index
        end = t[-1] + pd.Timedelta(days=1)
        sig_t = t[s.confirm_i.to_numpy()]
        rows = pd.DataFrame({
            "strategy": self.name, "signal_time": sig_t, "sig_i": s.confirm_i.to_numpy(), "side": 1,
            "limit_price": [_g_price(o, h, l, c, g, self.entry) for g in s.g_i],
            "stop": s.swing_low.to_numpy() * (1 - self.buffer),
            "time_stop": end, "tp1_r": self.target_r, "tp1_level": np.nan, "tp1_frac": 1.0,
            "tp2_r": np.nan, "tp2_level": np.nan, "kind": f"{self.level}/{self.entry}",
            "g_time": t[s.g_i.to_numpy()], "low_time": t[s.low_i.to_numpy()],
            "cross_time": t[s.cross_i.to_numpy()], "lv_g_level": s.level.to_numpy(),
        })
        # no time limit, but the next confirmed setup replaces a waiting order
        rows["limit_until"] = list(sig_t[1:] + pd.Timedelta("1ns")) + [end]
        return rows


def ny_open_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Per weekday (New York date): the time of the 09:30 open and the lows that could be swept there,
    each with whether it was still unbroken at 09:30 NY.
      tokyo    - Tokyo session low (09:00-15:30 Tokyo time, the same date)
      london   - London session low (08:00 London time until the New York open)
      prev_day - the previous UTC day's low
      day      - the low of today so far (00:00 UTC to 09:30 NY)"""
    lo = df["low"]
    days = pd.Index(sorted({d.date() for d in df.index.tz_convert("America/New_York")}))
    rows = []
    for d in days:
        if d.weekday() >= 5:
            continue
        ny_open = pd.Timestamp(f"{d} 09:30", tz="America/New_York").tz_convert("UTC")
        utc0 = pd.Timestamp(f"{d}", tz="UTC")
        win = {
            "tokyo": (pd.Timestamp(f"{d} 09:00", tz="Asia/Tokyo"), pd.Timestamp(f"{d} 15:30", tz="Asia/Tokyo")),
            "london": (pd.Timestamp(f"{d} 08:00", tz="Europe/London"), ny_open),
            "prev_day": (utc0 - pd.Timedelta("1D"), utc0),
            "day": (utc0, ny_open),
        }
        row = {"date": d, "ny_open": ny_open}
        for k, (a, b) in win.items():
            a, b = a.tz_convert("UTC"), b.tz_convert("UTC")
            seg = lo.loc[a:b - pd.Timedelta("1ns")]
            if seg.empty:
                row[k], row[k + "_intact"] = np.nan, False
                continue
            v = seg.min()
            after = lo.loc[b:ny_open - pd.Timedelta("1ns")]
            row[k], row[k + "_intact"] = v, bool(after.empty or after.min() >= v)
        rows.append(row)
    return pd.DataFrame(rows)


SWEEP_LEVELS = ("tokyo", "london", "prev_day", "day")


def ny_open_sweep_signals(df: pd.DataFrame, signals: pd.DataFrame, low_from: str = "09:30",
                          low_until: str = "11:00", confirm_until: str = "12:00",
                          levels=("tokyo", "london", "prev_day")) -> pd.DataFrame:
    """Keep the setups whose swing low formed in the New York window and took out one of `levels`
    (unbroken until 09:30 NY), confirmed before `confirm_until` NY. First one per day.
    The kept orders wait without a time limit until the next kept setup."""
    if signals.empty:
        return signals
    lv = ny_open_levels(df).set_index("date")
    low_ny = signals.low_time.dt.tz_convert("America/New_York")
    conf_ny = signals.signal_time.dt.tz_convert("America/New_York")
    out = []
    for i, s in signals.iterrows():
        d = low_ny[i].date()
        if d not in lv.index:
            continue
        a = pd.Timestamp(f"{d} {low_from}", tz="America/New_York")
        b = pd.Timestamp(f"{d} {low_until}", tz="America/New_York")
        c = pd.Timestamp(f"{d} {confirm_until}", tz="America/New_York")
        if not (a <= low_ny[i] < b and conf_ny[i] < c):
            continue
        swing_low = df["low"].iloc[df.index.get_loc(s.low_time)]
        swept = [k for k in levels if lv.at[d, k + "_intact"] and swing_low < lv.at[d, k]]
        if swept:
            out.append({**s.to_dict(), "swept": "+".join(swept), "date": d})
    if not out:
        return signals.iloc[0:0]
    res = pd.DataFrame(out).drop_duplicates("date").drop(columns="date").reset_index(drop=True)
    end = df.index[-1] + pd.Timedelta(days=1)
    res["limit_until"] = list(res.signal_time.iloc[1:] + pd.Timedelta("1ns")) + [end]
    return res


def main():
    from session_backtester import SessionBacktester
    from session_tools import load_3m

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/BTC-USDT-SWAP_3m.csv")
    ap.add_argument("--since", default="2026-01-01")
    ap.add_argument("--lookback", type=int, default=20)
    args = ap.parse_args()
    df = load_3m(args.data)
    df = df.loc[pd.Timestamp(args.since, tz="UTC") - pd.Timedelta(hours=6):]
    rows = []
    for level in LEVELS:
        for entry in ENTRIES:
            for tr in (1.0, 2.0, 3.0):
                strat = LastGreenReversal(level, entry, tr, args.lookback)
                sig = strat.analyze(df)
                sig = sig[sig.signal_time >= pd.Timestamp(args.since, tz="UTC")]
                res = SessionBacktester(df, sig, max_trades_day=1000, max_losses_day=1000,
                                        strategy_name=strat.name).run()
                rows.append(summarize(res, level, entry, tr, len(sig)))
    print(pd.DataFrame(rows).to_string(index=False))


def summarize(res, level, entry, target_r, n_setups):
    t, sk = res["trades"], res["skipped"]
    reasons = sk.reason.value_counts().to_dict() if len(sk) else {}
    r = t.r.to_numpy() if len(t) else np.array([])
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()) if len(r) else 0.0
    return {"level": level, "entry": entry, "target": f"{target_r:g}R", "setups": n_setups,
            "not_filled": reasons.get("limit not filled", 0), "too_close": reasons.get("stop too close", 0),
            "busy": reasons.get("position open", 0), "trades": len(t),
            "win%": round(100 * (r > 0).mean(), 1) if len(r) else np.nan,
            "avg_R": round(r.mean(), 3) if len(r) else np.nan, "total_R": round(r.sum(), 1),
            "PF": round(r[r > 0].sum() / -r[r < 0].sum(), 2) if (r < 0).any() else np.nan,
            "maxDD_R": round(dd, 1), "stop%_med": round(t.stop_pct.median(), 3) if len(t) else np.nan}


if __name__ == "__main__":
    main()
