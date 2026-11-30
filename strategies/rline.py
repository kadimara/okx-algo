"""
R-line decision after a level break (shared by S1 London ORB and S2 NY Sweep).

For a break of a HIGH (side=+1; a break of a low is the mirror image):
  B  = break candle: the first 3m candle that trades beyond the level (high > level)
  R  = the last candle against the break direction before B (the last red candle before a high
       break). R's open (the top of that red candle) is the R-line.
Then, on the candles after B (at most confirm_bars of them), whichever comes first decides:
  FAKEOUT -> fade (trade against the break): a red candle closes below R's open.
             Stop = the most extreme price since B (highest high) + buffer.
  HOLD    -> continuation (trade with the break): no candle has closed below R's open, and
             hold_mode "close_beyond_level": a green candle closes above the level (default), or
             hold_mode "any_same_color_candle": any green candle.
             require_pullback=True: at least one red candle after B must come first.
             Stop = R's open - buffer.
Neither within confirm_bars (or before the window ends) -> no trade.
The decision is made at the CLOSE of the deciding candle; the engine enters at the next open.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RLineParams:
    confirm_bars: int = 5
    hold_mode: str = "close_beyond_level"     # or "any_same_color_candle"
    require_pullback: bool = False
    buffer: float = 20.0                      # USD beyond the stop reference
    lookback: int = 60                        # candles searched back from B for R
    trades: str = "both"                      # "both", "fade" or "hold"


def find_break(h: np.ndarray, l: np.ndarray, i0: int, i1: int, hi_level: float, lo_level: float):
    """First candle in [i0, i1) that trades beyond either level -> (index, side) or (None, 0).
    A candle that pierces both levels is ambiguous and ends the search."""
    for j in range(i0, i1):
        up, dn = h[j] > hi_level, l[j] < lo_level
        if up and dn:
            return None, 0
        if up:
            return j, 1
        if dn:
            return j, -1
    return None, 0


def decide(o, h, l, c, b: int, side: int, level: float, end: int, p: RLineParams) -> Optional[dict]:
    """Decision after break candle b. end = first candle index that may no longer decide."""
    # R: last candle against the break direction before B
    r = None
    for k in range(b - 1, max(-1, b - 1 - p.lookback), -1):
        if (c[k] < o[k]) if side == 1 else (c[k] > o[k]):
            r = k
            break
    if r is None:
        return None
    r_open = o[r]
    ext = h[b] if side == 1 else l[b]
    pulled_back = False
    for k in range(b + 1, min(b + 1 + p.confirm_bars, end)):
        ext = max(ext, h[k]) if side == 1 else min(ext, l[k])
        against = (c[k] < o[k]) if side == 1 else (c[k] > o[k])     # red after a high break
        with_ = (c[k] > o[k]) if side == 1 else (c[k] < o[k])       # green after a high break
        if against and side * (c[k] - r_open) < 0:                  # closes beyond R's open
            if p.trades == "hold":
                return None
            return {"kind": "fade", "dec_i": k, "trade_side": -side,
                    "stop": ext + side * p.buffer, "r_i": r, "r_open": r_open, "b_i": b}
        if against:
            pulled_back = True
        if with_ and (pulled_back or not p.require_pullback):
            beyond = side * (c[k] - level) > 0
            if p.hold_mode == "any_same_color_candle" or beyond:
                if p.trades == "fade":
                    return None
                return {"kind": "hold", "dec_i": k, "trade_side": side,
                        "stop": r_open - side * p.buffer, "r_i": r, "r_open": r_open, "b_i": b}
    return None
