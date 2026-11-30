"""
Strategy 1: London Opening Range Breakout (3m candles).

  Asian range   high / low 00:00-07:00 London
  Opening range high / low 08:00-08:30 London (or_minutes)
  Size filter   skip the day if OR width < atr_min or > atr_max of the 14-day ATR
                (ATR of completed UTC days only)
  Entry         first 3m candle that CLOSES outside the OR, closing between the OR end
                and 10:30 London. Long: close > OR high and > session VWAP and above the
                trend line. Short mirrored. Trend line (trend): "sma_h" = SMA of the last 336
                completed 1h closes = 14 days (default), "sma_d" = SMA of the last 14
                completed daily closes, "ema_1h" = EMA20 of completed 1h closes,
                "none" = no trend filter. Fill at the next candle's open (engine).
                first_break_only=True: if that first close outside fails a filter, no trade
                that day; False: keep looking for a close that passes all filters.
  Level break   level_break: the breakout must also break the Asian range and/or the previous
                trading day's high / low (UTC day; Monday uses Friday). The trigger line is then
                the farthest of the OR line and the required level(s):
                "none" = OR only, "asia" (default), "pd", "either" = Asia OR previous day, "both".
  Strength      the breakout candle must be strong: its range (strength_on="range", default) or body
                ("body") >= strength x the average 3m candle range = ATR(14) of the 3m candles up to
                the candle before (default 1.0; 0 = off)
  Confirmation  confirm=1: the candle(s) after the breakout must open AND close beyond the trigger
                line; one that closes back inside = a liquidity sweep: no trade on it, keep looking
                for a new breakout. The signal is the close of the last confirmation candle
  Entry type    entry="limit" (default): after that close, a limit order on the broken OR line
                (buy at the OR high / sell at the OR low), valid until 10:30 London; no retest = no
                trade. entry="market": fill at the next candle's open.
  Stop          OR midpoint (stop_mode "mid") or the opposite side of the OR ("opposite")
  Targets       default one take profit for the whole position at target_r (3R), no break-even.
                Partial mode (tp1_frac < 1): tp1_frac at tp1_r R, stop to break-even, the rest at
                target_r R or at the Asian high / low (use_asia_target) if nearer
  Time stop     flat at 11:00 London; one trade per day

analyze() returns one row per signal; the SessionBacktester executes them.
All times are London wall-clock times converted per date (daylight saving safe).
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from session_tools import LONDON, at, bar_length, plus_minutes
from strategies.rline import RLineParams, decide, find_break


@dataclass
class LondonORBParams:
    or_minutes: int = 30
    atr_min: float = 0.10
    atr_max: float = 0.40
    use_vwap: bool = True
    entry: str = "limit"            # "limit" = buy/sell limit on the broken trigger line after the breakout
                                    # close (valid until entry_end), "market" = next candle's open
    trend: str = "sma_h"            # "sma_h", "sma_d", "ema_1h" or "none"
    level_break: str = "asia"       # "none", "asia" (default), "pd", "either", "both"
    trigger: str = "rline"          # "rline" (R-line fade / hold decision, default) or "confirm" (breakout
                                    # close + open/close confirmation candle, limit entry)
    rline: RLineParams = field(default_factory=RLineParams)
    strength: float = 1.0           # breakout candle >= strength x ATR(14) of the 3m candles; 0 = off
    confirm: int = 1                # candles after the breakout that must open AND close beyond the line
                                    # (filters liquidity sweeps); 0 = off
    strength_on: str = "range"      # "range" (high - low) or "body" (|close - open|)
    first_break_only: bool = True
    stop_mode: str = "mid"          # "mid" or "opposite"
    tp1_r: float = 1.0
    tp1_frac: float = 1.0           # 1.0 = one take profit for the whole position at target_r (no break-even)
    target_r: float = 3.0
    use_asia_target: bool = False   # with partials: the rest also exits at the Asian high / low if nearer
    skip_weekends: bool = True
    skip_fomc: bool = True
    asia_start: str = "00:00"
    asia_end: str = "07:00"
    or_start: str = "08:00"
    entry_end: str = "10:30"
    flat_at: str = "11:00"


class LondonORB:
    name = "S1 London ORB"

    def __init__(self, params: LondonORBParams = None, calendar: dict = None):
        self.p = params or LondonORBParams()
        self.cal = calendar or {}

    def describe(self) -> str:
        p = self.p
        return (f"{self.name} (OR {p.or_minutes}m, ATR {p.atr_min:.2f}-{p.atr_max:.2f}, "
                f"vwap {'on' if p.use_vwap else 'off'}, trend {p.trend}, "
                f"break {p.level_break}, " + (
                    f"R-line {p.rline.confirm_bars} bars, hold {p.rline.hold_mode}, pullback "
                    f"{'yes' if p.rline.require_pullback else 'no'}, {p.rline.trades}, market entry"
                    if p.trigger == "rline" else
                    f"strength {p.strength:g}x {p.strength_on}, confirm {p.confirm}, {p.entry} entry, "
                    f"stop {p.stop_mode}") + f", target {p.target_r}R)")

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """df: 3m candles with vwap, atr_d, ema_1h, sma_d, sma_h columns (session_tools.add_indicators)."""
        p = self.p
        tn = df.index.as_unit("ns").asi8
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        vwap, atr, atr3 = (df[k].to_numpy(float) for k in ("vwap", "atr_d", "atr_3m"))
        if p.trend not in ("sma_h", "sma_d", "ema_1h", "none"):
            raise ValueError("trend must be sma_h, sma_d, ema_1h or none")
        trend = df[p.trend].to_numpy(float) if p.trend != "none" else np.full(len(df), np.nan)
        bar = bar_length(df)
        end_close = df.index[-1] + bar
        fomc = self.cal.get("FOMC", set())
        idx = lambda t: int(np.searchsorted(tn, t.value))
        or_end = plus_minutes(p.or_start, p.or_minutes)
        if p.level_break not in ("none", "asia", "pd", "either", "both"):
            raise ValueError("level_break must be none, asia, pd, either or both")
        daily = df.resample("1D").agg({"high": "max", "low": "min"})   # UTC days
        prev_bday = lambda d: (pd.Timestamp(d) - pd.offsets.BDay(1)).tz_localize("UTC")

        def trigger_line(side, base, asia, pdl):
            """Farthest of the OR line and the required level(s), in the breakout direction."""
            far = max if side == 1 else min
            near = min if side == 1 else max
            lv = {"none": None, "asia": asia, "pd": pdl,
                  "either": near(asia, pdl), "both": far(asia, pdl)}[p.level_break]
            return base if lv is None or not np.isfinite(lv) else far(base, lv)

        rows = []
        days = pd.date_range(df.index[0].date(), df.index[-1].date(), freq="B" if p.skip_weekends else "D")
        for day in days:
            d = day.date()
            if p.skip_fomc and d in fomc:
                continue
            a0, a1 = at(d, p.asia_start, LONDON), at(d, p.asia_end, LONDON)
            r0, r1 = at(d, p.or_start, LONDON), at(d, or_end, LONDON)
            e1, flat = at(d, p.entry_end, LONDON), at(d, p.flat_at, LONDON)
            if a0 < df.index[0] or flat > end_close:
                continue
            ia0, ia1, ir0, ir1, ie1 = idx(a0), idx(a1), idx(r0), idx(r1), idx(e1)
            # skip days with missing candles in the ranges
            if ia1 - ia0 != (a1 - a0) // bar or ir1 - ir0 != (r1 - r0) // bar or ie1 - ir1 != (e1 - r1) // bar:
                continue
            ah, al = h[ia0:ia1].max(), l[ia0:ia1].min()
            pk = prev_bday(d)
            pdh, pdl = (daily.at[pk, "high"], daily.at[pk, "low"]) if pk in daily.index else (np.nan, np.nan)
            if p.level_break in ("pd", "either", "both") and not np.isfinite(pdh):
                continue
            orh, orl = h[ir0:ir1].max(), l[ir0:ir1].min()
            a = atr[ir1 - 1]                      # known at the close of the OR
            if not np.isfinite(a) or a <= 0:
                continue
            ratio = (orh - orl) / a
            if ratio < p.atr_min or ratio > p.atr_max:
                continue
            up_line, dn_line = trigger_line(1, orh, ah, pdh), trigger_line(-1, orl, al, pdl)
            base = {"strategy": self.name, "day": d, "tp1_level": np.nan, "tp1_frac": p.tp1_frac,
                    "tp1_r": p.target_r if p.tp1_frac >= 1 else p.tp1_r, "tp2_r": p.target_r,
                    "time_stop": flat, "atr_d": a, "or_atr": ratio, "limit_until": e1,
                    "lv_or_high": orh, "lv_or_low": orl, "lv_asia_high": ah, "lv_asia_low": al,
                    "lv_pd_high": pdh, "lv_pd_low": pdl, "level_break": p.level_break, "plot_from": a0}
            if p.trigger == "rline":
                b, bside = find_break(h, l, ir1, ie1, up_line, dn_line)
                if b is None:
                    continue
                line = up_line if bside == 1 else dn_line
                dec = decide(o, h, l, c, b, bside, line, ie1, p.rline)
                if dec is None:
                    continue
                k, side = dec["dec_i"], dec["trade_side"]
                ok = True                                            # filters on the TRADE direction
                if p.use_vwap:
                    ok &= bool(np.isfinite(vwap[k]) and side * (c[k] - vwap[k]) > 0)
                if p.trend != "none":
                    ok &= bool(np.isfinite(trend[k]) and side * (c[k] - trend[k]) > 0)
                if not ok:
                    continue
                rows.append({**base, "sig_i": k, "signal_time": df.index[k], "break_time": df.index[b],
                             "side": side, "stop": dec["stop"], "kind": dec["kind"],
                             "tp2_level": np.nan, "limit_price": np.nan, "trigger_line": line,
                             "lv_r_open": dec["r_open"], "r_time": df.index[dec["r_i"]],
                             "lv_vwap": vwap[k], "lv_trend": trend[k]})
                continue
            j = ir1 - 1
            while j + 1 < ie1:
                j += 1
                up, dn = c[j] > up_line, c[j] < dn_line
                if not (up or dn):
                    continue
                side = 1 if up else -1
                ok = True
                if p.use_vwap:
                    ok &= bool(np.isfinite(vwap[j]) and side * (c[j] - vwap[j]) > 0)
                if p.trend != "none":
                    ok &= bool(np.isfinite(trend[j]) and side * (c[j] - trend[j]) > 0)
                if p.strength > 0:
                    size = (h[j] - l[j]) if p.strength_on == "range" else abs(c[j] - o[j])
                    ok &= bool(np.isfinite(atr3[j - 1]) and size >= p.strength * atr3[j - 1])
                if not ok:
                    if p.first_break_only:
                        break
                    continue
                line = up_line if side == 1 else dn_line
                jj, swept = j, False
                for q in range(j + 1, j + 1 + p.confirm):          # acceptance beyond the line
                    if q >= ie1 or not (side * (o[q] - line) > 0 and side * (c[q] - line) > 0):
                        swept = True
                        break
                    jj = q
                if swept:
                    continue                                         # sweep: wait for a new breakout
                mid = (orh + orl) / 2
                stop = mid if p.stop_mode == "mid" else (orl if side == 1 else orh)
                rows.append({
                    "strategy": self.name, "day": d, "sig_i": jj, "signal_time": df.index[jj], "break_time": df.index[j],
                    "side": side, "stop": stop,
                    "tp1_r": p.target_r if p.tp1_frac >= 1 else p.tp1_r, "tp1_level": np.nan,
                    "tp1_frac": p.tp1_frac,
                    "tp2_r": p.target_r,
                    "tp2_level": (ah if side == 1 else al) if p.use_asia_target else np.nan,
                    "time_stop": flat, "atr_d": a, "or_atr": ratio,
                    "limit_price": (up_line if side == 1 else dn_line) if p.entry == "limit" else np.nan,
                    "limit_until": e1,
                    "lv_or_high": orh, "lv_or_low": orl, "lv_asia_high": ah, "lv_asia_low": al,
                    "lv_pd_high": pdh, "lv_pd_low": pdl, "level_break": p.level_break, "trigger_line": up_line if side == 1 else dn_line,
                    "lv_vwap": vwap[j], "lv_trend": trend[j], "break_strength": (h[j] - l[j]) / atr3[j - 1],
                    "plot_from": a0,
                })
                break
        return pd.DataFrame(rows)

    def params(self) -> dict:
        return asdict(self.p)
