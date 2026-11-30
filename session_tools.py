"""
Session times and indicators for the intraday session strategies.

All session times are wall-clock times in a named timezone (Europe/London,
America/New_York, Europe/Amsterdam). They are converted to UTC per date with
pandas/zoneinfo, so daylight saving is handled automatically. No UTC offsets are
hardcoded anywhere.

Indicators are lookahead-free when used at a candle's CLOSE:
  session_vwap  - cumulative typical price x volume since 00:00 UTC, including the candle itself
  daily_atr     - Wilder ATR(14) of UTC daily bars; a day's value is only visible after that day closed
  ema_1h        - EMA(20) of 1h closes; an hour's value is only visible after that hour closed
  sma_d         - SMA(14) of UTC daily closes; a day's close is only used after that day closed
  atr_3m        - Wilder ATR(14) of the 3m candles themselves (includes the candle it is on)
  sma_h         - SMA(336) of 1h closes (14 days x 24h); an hour's close is only used after that hour closed
"""
from pathlib import Path

import numpy as np
import pandas as pd



def wilder_atr(df: pd.DataFrame, length: int = 14) -> np.ndarray:
    """Wilder ATR (same as Pine's ta.atr): RMA of the true range, seeded with an SMA.
    The value at a candle includes that candle."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1).to_numpy()
    atr = np.full(len(tr), np.nan)
    if len(tr) >= length:
        atr[length - 1] = tr[:length].mean()
        for i in range(length, len(tr)):
            atr[i] = (atr[i - 1] * (length - 1) + tr[i]) / length
    return atr

LONDON, NEW_YORK, CET = "Europe/London", "America/New_York", "Europe/Amsterdam"


def at(day, hm: str, tz: str) -> pd.Timestamp:
    """Wall-clock time `hm` ("08:30") on calendar date `day` in timezone `tz`, as a UTC timestamp."""
    d = pd.Timestamp(day).date()
    return pd.Timestamp(f"{d} {hm}", tz=tz).tz_convert("UTC")


def plus_minutes(hm: str, minutes: int) -> str:
    t = pd.Timestamp(f"2000-01-01 {hm}") + pd.Timedelta(minutes=minutes)
    return f"{t:%H:%M}"


def load_3m(path: str = "data/BTC-USDT-SWAP_3m.csv") -> pd.DataFrame:
    p = Path(path)
    df = pd.read_pickle(p) if p.suffix == ".pkl" else pd.read_csv(p, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC").as_unit("ns")
    df.index.name = "time"
    return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def bar_length(df: pd.DataFrame) -> pd.Timedelta:
    return pd.Timedelta(np.median(np.diff(df.index.as_unit("ns").asi8)), "ns")


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP of the typical price (hlc3), reset at 00:00 UTC. Value at a candle includes that candle."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df.index.floor("1D")
    pv = (tp * df["volume"]).groupby(day).cumsum()
    vol = df["volume"].groupby(day).cumsum()
    return (pv / vol.replace(0, np.nan)).rename("vwap")


def _known_at_close(values: pd.Series, period: pd.Timedelta, df: pd.DataFrame) -> pd.Series:
    """Map higher-timeframe values (indexed by bar OPEN time) to the candles of df.
    A value becomes usable at the close of its bar; a candle uses what is known at its own close."""
    avail = values.copy()
    avail.index = avail.index + period                   # time the bar closed
    close_t = df.index + bar_length(df)                  # time each candle closes
    out = avail.dropna().reindex(avail.index.union(close_t)).ffill().reindex(close_t)
    return pd.Series(out.to_numpy(), index=df.index)


def daily_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Wilder ATR of completed UTC daily bars (in price units)."""
    d = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    # drop a last day that is not complete yet
    if d.index[-1] + pd.Timedelta("1D") > df.index[-1] + bar_length(df):
        d = d.iloc[:-1]
    atr = pd.Series(wilder_atr(d, length), index=d.index)
    return _known_at_close(atr, pd.Timedelta("1D"), df).rename("atr_d")


def ema_1h(df: pd.DataFrame, length: int = 20) -> pd.Series:
    """EMA of completed 1h closes."""
    h = df["close"].resample("1h").last().dropna()
    if h.index[-1] + pd.Timedelta("1h") > df.index[-1] + bar_length(df):
        h = h.iloc[:-1]
    ema = h.ewm(span=length, adjust=False).mean()
    return _known_at_close(ema, pd.Timedelta("1h"), df).rename("ema_1h")


def _daily_bars(df: pd.DataFrame) -> pd.DataFrame:
    d = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if d.index[-1] + pd.Timedelta("1D") > df.index[-1] + bar_length(df):
        d = d.iloc[:-1]                                  # last day not complete yet
    return d


def sma_daily(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """SMA of the last `length` completed UTC daily closes."""
    sma = _daily_bars(df)["close"].rolling(length).mean()
    return _known_at_close(sma, pd.Timedelta("1D"), df).rename("sma_d")


def sma_hourly(df: pd.DataFrame, hours: int = 336) -> pd.Series:
    """SMA of the last `hours` completed 1h closes (default 14 days)."""
    h = df["close"].resample("1h").last().dropna()
    if h.index[-1] + pd.Timedelta("1h") > df.index[-1] + bar_length(df):
        h = h.iloc[:-1]
    return _known_at_close(h.rolling(hours).mean(), pd.Timedelta("1h"), df).rename("sma_h")


def add_indicators(df: pd.DataFrame, atr_len: int = 14, ema_len: int = 20, sma_days: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["vwap"] = session_vwap(df)
    out["atr_d"] = daily_atr(df, atr_len)
    out["ema_1h"] = ema_1h(df, ema_len)
    out["sma_d"] = sma_daily(df, sma_days)
    out["sma_h"] = sma_hourly(df, sma_days * 24)
    out["atr_3m"] = wilder_atr(df, atr_len)
    return out


def load_calendar(path: str = "econ_calendar.csv") -> dict:
    """{"FOMC": set(dates), "CPI": set(dates), "NFP": set(dates)}; dates are US (New York) calendar dates."""
    cal = pd.read_csv(path, comment="#")
    out = {}
    for ev, g in cal.groupby("event"):
        out[ev] = set(pd.to_datetime(g["date"]).dt.date)
    return out


# ---------------------------------------------------------------- "Sessie H/L v7" (TradingView port)
TOKYO = "Asia/Tokyo"
TICK = 0.1                                  # BTC-USDT-SWAP price step


def in_session(index: pd.DatetimeIndex, window: str, tz: str) -> np.ndarray:
    """True for bars whose OPEN time is inside window ("HHMM-HHMM", wall clock in tz, every day)."""
    a, b = window.split("-")
    s, e = int(a[:2]) * 60 + int(a[2:]), int(b[:2]) * 60 + int(b[2:])
    loc = index.tz_convert(tz)
    m = np.asarray(loc.hour * 60 + loc.minute)
    return (m >= s) & (m < e) if s < e else (m >= s) | (m < e)


class _Levels:
    """One levels() call of the Pine script: the high / low of a period become lines that run right
    until price breaks through them. live: drawn (and moving) while the period runs. keep_prev: the
    period before stays as well. Lines hold bar positions; x2 None = still extending to the right."""

    def __init__(self, keep_prev: bool, live: bool):
        self.keep_prev, self.live = keep_prev, live
        self.hi = self.lo = self.hiB = self.loB = None
        self.hL = self.lL = self.pH = self.pL = None
        self.hAct = self.lAct = self.pHAct = self.pLAct = False

    @staticmethod
    def _ext(line, act, is_high, i, high, low):
        if act and line is not None:
            line["x2"] = max(i, line["x1"] + 1)
            if (high > line["y"]) if is_high else (low < line["y"]):
                act, line["extend"] = False, False           # broken -> stops here
        return act

    def step(self, i, high, low, in_p, start, end):
        if start:                                            # new period: old lines go (or become "previous")
            self.pH = self.pL = None
            if self.keep_prev:
                self.pH, self.pL, self.pHAct, self.pLAct = self.hL, self.lL, self.hAct, self.lAct
            self.hL = self.lL = None
            self.hAct = self.lAct = False
        if end and self.hi is not None:                      # period over: high / low become breakable
            if not self.live:
                self.hL = {"y": self.hi, "x1": self.hiB, "x2": i, "extend": True}
                self.lL = {"y": self.lo, "x1": self.loB, "x2": i, "extend": True}
            self.hAct = self.lAct = True
        if start:
            self.hi, self.lo, self.hiB, self.loB = high, low, i, i
            if self.live:
                self.hL = {"y": high, "x1": i, "x2": i + 1, "extend": True}
                self.lL = {"y": low, "x1": i, "x2": i + 1, "extend": True}
        elif in_p and self.hi is not None:
            if high > self.hi:
                self.hi, self.hiB = high, i
            if low < self.lo:
                self.lo, self.loB = low, i
            if self.live and self.hL is not None:
                self.hL.update(y=self.hi, x1=self.hiB, x2=i + 1)
                self.lL.update(y=self.lo, x1=self.loB, x2=i + 1)
        self.hAct = self._ext(self.hL, self.hAct, True, i, high, low)
        self.lAct = self._ext(self.lL, self.lAct, False, i, high, low)
        self.pHAct = self._ext(self.pH, self.pHAct, True, i, high, low)
        self.pLAct = self._ext(self.pL, self.pLAct, False, i, high, low)


def session_hl(bars: pd.DataFrame, tokyo: str = "0900-1530", london: str = "0800-1630",
               ny: str = "0930-1600", tol_ticks: int = 2, tick: float = TICK) -> list:
    """Port of the TradingView indicator "Sessie H/L v7", evaluated on these bars (any intraday timeframe).
    Session high / low of Tokyo, London and New York (each in its own local time; London stops when
    New York opens), plus the previous UTC day's high / low and the day before that. A line runs right
    from the candle that made the level until a candle trades through it, and stays until the same
    session starts again. Lines within tol_ticks of a higher-priority line are hidden
    (New York > London > Tokyo > previous day > day before).
    Returns the lines visible at the last bar: dicts with name, kind, price, t1, t2 (None = still running)."""
    idx = bars.index
    in_tk = in_session(idx, tokyo, TOKYO)
    in_ny = in_session(idx, ny, NEW_YORK)
    in_lo = in_session(idx, london, LONDON) & ~in_ny
    day = np.asarray(idx.tz_convert("UTC").floor("1D").asi8)
    new_day = np.r_[False, day[1:] != day[:-1]]
    sess = [(_Levels(False, True), s) for s in (in_ny, in_lo, in_tk)]
    daily = _Levels(True, False)
    hi, lo = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    for i in range(len(bars)):
        for lv, s in sess:
            prev = s[i - 1] if i else False
            lv.step(i, hi[i], lo[i], s[i], s[i] and not prev, (not s[i]) and prev)
        daily.step(i, hi[i], lo[i], True, new_day[i], new_day[i])

    (ny_, lo_, tk_) = (lv for lv, _ in sess)
    order = [("ny", "high", ny_.hL), ("ny", "low", ny_.lL), ("london", "high", lo_.hL), ("london", "low", lo_.lL),
             ("tokyo", "high", tk_.hL), ("tokyo", "low", tk_.lL), ("prev_day", "high", daily.hL),
             ("prev_day", "low", daily.lL), ("day_before", "high", daily.pH), ("day_before", "low", daily.pL)]
    out, shown = [], []
    for name, kind, line in order:
        if line is None:
            continue
        y = line["y"]
        if any(abs(v - y) <= tol_ticks * tick + tick / 2 for v in shown):
            continue                                         # same price as a higher-priority line
        shown.append(y)
        t2 = None if line["extend"] else idx[min(line["x2"], len(idx) - 1)]
        out.append({"name": name, "kind": kind, "price": y, "t1": idx[line["x1"]], "t2": t2})
    return out
