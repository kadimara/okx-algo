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
