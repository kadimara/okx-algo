"""
Strategy 2: New York open sweep and reverse (3m candles).

  London range  high / low from 08:00 London until the New York open (09:30 New York)
  Window        signal candles closing between 09:30 and 10:30 New York
  Short         price trades above the London high (from 09:30), then a 3m candle closes
                back below it -> sell at the next candle's open (engine)
  Long          mirrored at the London low
  Invalidation  two consecutive 3m closes beyond the level before the trigger:
                invalidation="day"  -> no trade that day (as specified)
                invalidation="side" -> only that side is off for the day
  Stop          sweep extreme +/- buffer (USD, default 20)
  Targets       tp1_frac at the London midpoint, stop to break-even; the rest at the
                opposite London extreme
  Time stop     flat at 12:00 New York; one trade per day
  News          on CPI / NFP days no signal before news_until New York time

All times are wall-clock times in their own timezone, converted per date.
"""
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from session_tools import LONDON, NEW_YORK, at, bar_length
from strategies.rline import RLineParams, decide, find_break


@dataclass
class NYSweepParams:
    buffer: float = 20.0
    tp1_frac: float = 0.5
    invalidation: str = "day"        # "day" or "side" (sweep trigger only)
    trigger: str = "rline"           # "rline" (R-line fade / hold decision, default) or "sweep" (old trigger)
    rline: RLineParams = field(default_factory=RLineParams)   # its buffer is replaced by `buffer` above
    hold_target_r: float = 3.0       # R-line HOLD trades: one take profit at this R (fades keep the
                                     # London mid / opposite extreme targets)
    skip_weekends: bool = True
    skip_fomc: bool = True
    news_filter: bool = True
    news_until: str = "08:45"        # New York time; the window starts 09:30, so this default never blocks
    london_start: str = "08:00"      # London time
    ny_open: str = "09:30"
    entry_end: str = "10:30"
    flat_at: str = "12:00"


class NYSweep:
    name = "S2 NY Sweep"

    def __init__(self, params: NYSweepParams = None, calendar: dict = None):
        self.p = params or NYSweepParams()
        self.cal = calendar or {}

    def describe(self) -> str:
        p = self.p
        if p.trigger == "rline":
            r = p.rline
            return (f"{self.name} (R-line {r.confirm_bars} bars, hold {r.hold_mode}, pullback "
                    f"{'yes' if r.require_pullback else 'no'}, {r.trades}, buffer ${p.buffer:g}, "
                    f"hold target {p.hold_target_r}R)")
        return f"{self.name} (buffer ${p.buffer:g}, invalidation per {p.invalidation})"

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        tn = df.index.as_unit("ns").asi8
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        atr = df["atr_d"].to_numpy(float)
        bar = bar_length(df)
        end_close = df.index[-1] + bar
        fomc = self.cal.get("FOMC", set())
        news = self.cal.get("CPI", set()) | self.cal.get("NFP", set())
        idx = lambda t: int(np.searchsorted(tn, t.value))

        rows = []
        days = pd.date_range(df.index[0].date(), df.index[-1].date(), freq="B" if p.skip_weekends else "D")
        for day in days:
            d = day.date()
            if p.skip_fomc and d in fomc:
                continue
            l0, l1 = at(d, p.london_start, LONDON), at(d, p.ny_open, NEW_YORK)
            w1, flat = at(d, p.entry_end, NEW_YORK), at(d, p.flat_at, NEW_YORK)
            if l0 < df.index[0] or flat > end_close:
                continue
            il0, il1, iw1 = idx(l0), idx(l1), idx(w1)
            if il1 - il0 != (l1 - l0) // bar or iw1 - il1 != (w1 - l1) // bar:
                continue
            lh, ll = h[il0:il1].max(), l[il0:il1].min()
            mid = (lh + ll) / 2
            earliest = at(d, p.news_until, NEW_YORK) if (p.news_filter and d in news) else None
            if p.trigger == "rline":
                b, bside = find_break(h, l, il1, iw1, lh, ll)
                if b is None:
                    continue
                rp = replace(p.rline, buffer=p.buffer)
                dec = decide(o, h, l, c, b, bside, lh if bside == 1 else ll, iw1, rp)
                if dec is None:
                    continue
                k, side = dec["dec_i"], dec["trade_side"]
                if earliest is not None and df.index[k] + bar < earliest:
                    continue
                fade = dec["kind"] == "fade"
                rows.append({
                    "strategy": self.name, "day": d, "sig_i": k, "signal_time": df.index[k],
                    "break_time": df.index[b], "side": side, "stop": dec["stop"], "kind": dec["kind"],
                    "tp1_r": np.nan if fade else p.hold_target_r, "tp1_level": mid if fade else np.nan,
                    "tp1_frac": p.tp1_frac if fade else 1.0,
                    "tp2_r": np.nan if fade else p.hold_target_r,
                    "tp2_level": (ll if side == -1 else lh) if fade else np.nan,
                    "time_stop": flat, "atr_d": atr[k], "or_atr": (lh - ll) / atr[k] if atr[k] else np.nan,
                    "lv_london_high": lh, "lv_london_low": ll, "lv_london_mid": mid,
                    "lv_r_open": dec["r_open"], "r_time": df.index[dec["r_i"]],
                    "plot_from": l0,
                })
                continue

            hi_ext, lo_ext = -np.inf, np.inf
            run_up = run_dn = 0
            dead = {1: False, -1: False}          # side -> invalidated
            for j in range(il1, iw1):
                hi_ext, lo_ext = max(hi_ext, h[j]), min(lo_ext, l[j])
                run_up = run_up + 1 if c[j] > lh else 0
                run_dn = run_dn + 1 if c[j] < ll else 0
                if run_up >= 2:
                    dead[-1] = True
                if run_dn >= 2:
                    dead[1] = True
                if p.invalidation == "day" and (dead[1] or dead[-1]):
                    break
                short = not dead[-1] and hi_ext > lh and c[j] < lh
                long_ = not dead[1] and lo_ext < ll and c[j] > ll
                if not (short or long_):
                    continue
                if short and long_:               # both levels swept and closed inside: ambiguous
                    break
                if earliest is not None and df.index[j] + bar < earliest:
                    continue
                side = -1 if short else 1
                stop = hi_ext + p.buffer if side == -1 else lo_ext - p.buffer
                rows.append({
                    "strategy": self.name, "day": d, "sig_i": j, "signal_time": df.index[j],
                    "side": side, "stop": stop,
                    "tp1_r": np.nan, "tp1_level": mid, "tp1_frac": p.tp1_frac,
                    "tp2_r": np.nan, "tp2_level": ll if side == -1 else lh,
                    "time_stop": flat, "atr_d": atr[j], "or_atr": (lh - ll) / atr[j] if atr[j] else np.nan,
                    "lv_london_high": lh, "lv_london_low": ll, "lv_london_mid": mid,
                    "lv_sweep": hi_ext if side == -1 else lo_ext,
                    "plot_from": l0,
                })
                break
        return pd.DataFrame(rows)

    def params(self) -> dict:
        return asdict(self.p)
