"""
Tests for the session backtest base: session windows across daylight-saving changes,
no lookahead in the indicators, and the engine's fill / exit rules.

  python -m pytest tests/test_session.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from session_backtester import SessionBacktester  # noqa: E402
from session_tools import LONDON, NEW_YORK, add_indicators, at  # noqa: E402

U = lambda s: pd.Timestamp(s, tz="UTC")


# ---------------------------------------------------------------- session windows / DST
@pytest.mark.parametrize("day, london_0800, ny_0930", [
    ("2024-01-15", "08:00", "14:30"),   # both on winter time
    ("2024-03-11", "08:00", "13:30"),   # US on summer time (10 Mar), UK not yet (31 Mar)
    ("2024-04-02", "07:00", "13:30"),   # both on summer time
    ("2024-10-28", "08:00", "13:30"),   # UK back on winter time (27 Oct), US not yet (3 Nov)
    ("2024-11-05", "08:00", "14:30"),   # both on winter time again
    ("2025-03-10", "08:00", "13:30"),   # US switched 9 Mar 2025, UK 30 Mar
    ("2025-03-31", "07:00", "13:30"),
])
def test_session_times_follow_dst(day, london_0800, ny_0930):
    assert at(day, "08:00", LONDON) == U(f"{day} {london_0800}")
    assert at(day, "09:30", NEW_YORK) == U(f"{day} {ny_0930}")


def test_cet_window():
    assert at("2024-01-15", "22:00", "Europe/Amsterdam") == U("2024-01-15 21:00")
    assert at("2024-07-15", "22:00", "Europe/Amsterdam") == U("2024-07-15 20:00")


# ---------------------------------------------------------------- synthetic data
def synth(days=40, seed=1, start="2024-02-26"):
    """Random-walk 3m candles with volume, covering the March 2024 DST changes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(U(start), periods=days * 480, freq="3min")
    ret = rng.normal(0, 0.0012, len(idx))
    close = 50_000 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[50_000], close[:-1]])
    wick = np.abs(rng.normal(0, 0.0008, len(idx))) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0008, len(idx))) * close
    vol = rng.uniform(100, 1000, len(idx))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


# ---------------------------------------------------------------- no lookahead
def test_indicators_have_no_lookahead():
    df = synth(days=30, seed=3)
    full = add_indicators(df)
    for cut in (df.index[5000], df.index[7777], df.index[12000]):
        part = add_indicators(df.loc[:cut])
        for col in ("vwap", "atr_d", "ema_1h", "sma_d", "sma_h"):
            a, b = full.loc[:cut, col], part[col]
            m = a.notna() & b.notna()
            assert np.allclose(a[m], b[m]), col
            # values available in the truncated set are never missing in the full set
            assert not (b.notna() & a.isna()).any(), col


# ---------------------------------------------------------------- engine rules
def candles(rows, start="2024-03-12 13:30"):
    idx = pd.date_range(U(start), periods=len(rows), freq="3min")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def signal(side=1, stop=99.0, tp1_r=1.0, tp2_r=2.0, n=None, ts_index=None, frac=0.5):
    return pd.DataFrame([{"strategy": "t", "day": None, "sig_i": 0, "signal_time": None, "side": side,
                          "stop": stop, "tp1_r": tp1_r, "tp1_level": np.nan, "tp1_frac": frac,
                          "tp2_r": tp2_r, "tp2_level": np.nan, "time_stop": ts_index, "atr_d": 1.0}])


def engine(c, sig, **kw):
    sig = sig.assign(signal_time=c.index[0])
    if sig["time_stop"].isna().all():
        sig["time_stop"] = c.index[-1] + pd.Timedelta("3min")
    kw = {"starting_cash": 100_000, "risk_pct": 1.0, "contract_size": 0.1, "max_leverage": 100,
          "maker_fee_pct": 0, "taker_fee_pct": 0, "slippage_pct": 0, "funding_pct_8h": 0, **kw}
    return SessionBacktester(c, sig, **kw).run()["trades"]


def test_stop_first_when_stop_and_target_in_same_candle():
    # long, entry 100 (open of candle 1), stop 99 -> TP1 101, TP2 102. Candle 1 reaches 98 and 103.
    c = candles([[100, 100, 100, 100], [100, 103, 98, 100], [100, 100, 100, 100]])
    t = engine(c, signal())
    assert len(t) == 1
    assert t.iloc[0]["reason"] == "stop" and not t.iloc[0]["tp1_hit"]
    assert t.iloc[0]["r"] == pytest.approx(-1.0)


def test_stop_first_short():
    c = candles([[100, 100, 100, 100], [100, 102, 97, 100], [100, 100, 100, 100]])
    t = engine(c, signal(side=-1, stop=101.0))
    assert t.iloc[0]["reason"] == "stop" and t.iloc[0]["r"] == pytest.approx(-1.0)


def test_partial_then_break_even_from_next_candle():
    # TP1 (101) in candle 1; candle 2 falls back to the entry -> rest out at break-even: +0.5R total
    c = candles([[100, 100, 100, 100], [100, 101.5, 99.5, 101], [101, 101.2, 99.9, 100], [100, 100, 100, 100]])
    t = engine(c, signal())
    r = t.iloc[0]
    assert r["tp1_hit"] and r["reason"] == "break-even"
    assert r["r"] == pytest.approx(0.5)


def test_tp1_and_tp2_same_candle():
    c = candles([[100, 100, 100, 100], [100, 102.5, 99.5, 102], [100, 100, 100, 100]])
    t = engine(c, signal())
    assert t.iloc[0]["reason"] == "target" and t.iloc[0]["r"] == pytest.approx(1.5)


def test_time_stop_exits_at_close_of_last_candle():
    c = candles([[100, 100, 100, 100], [100, 100.5, 99.5, 100.4], [100.4, 100.6, 100.2, 100.5],
                 [100.5, 105, 100.5, 105]])
    t = engine(c, signal(ts_index=c.index[3]))     # flat when candle 3 opens -> exit at candle 2's close
    assert t.iloc[0]["reason"] == "time"
    assert t.iloc[0]["exit"] == pytest.approx(100.5)


def test_zero_contracts_is_skipped():
    c = candles([[100, 100, 100, 100], [100, 100.5, 99.5, 100], [100, 100, 100, 100]])
    res = SessionBacktester(c, signal().assign(signal_time=c.index[0], time_stop=c.index[-1]),
                            starting_cash=1.0, contract_size=0.1).run()
    assert res["trades"].empty and res["skipped"]["reason"].iloc[0] == "size 0 contracts"


def test_daily_limits():
    c = candles([[100, 100, 100, 100]] + [[100, 100, 98, 98.5], [98.5, 98.5, 98.5, 98.5]] * 3)
    sig = pd.concat([signal(stop=99.0).assign(sig_i=i) for i in (0, 2, 4)], ignore_index=True)
    sig["signal_time"] = c.index[sig["sig_i"]]
    sig["time_stop"] = c.index[-1] + pd.Timedelta("3min")
    res = SessionBacktester(c, sig, starting_cash=100_000, max_leverage=100, max_trades_day=5,
                            max_losses_day=2).run()
    assert len(res["trades"]) == 2 and res["skipped"]["reason"].iloc[0] == "daily loss limit"


# ---------------------------------------------------------------- limit entries
def limit_signal(c, price, side=1, stop=99.0, until=None):
    return signal(side=side, stop=stop).assign(signal_time=c.index[0], limit_price=price,
                                               limit_until=until if until is not None else c.index[-1],
                                               time_stop=c.index[-1] + pd.Timedelta("3min"))


def test_limit_fills_on_retest_at_the_limit_price():
    # breakout candle 0 closed at 101; buy limit 100, stop 99 -> TP1 101, TP2 102.
    c = candles([[100, 101, 100, 101], [101, 101.5, 100.6, 101.2], [101.2, 101.3, 99.8, 100.5],
                 [100.5, 102.5, 100.4, 102.4], [102.4, 102.4, 102.4, 102.4]])
    t = SessionBacktester(c, limit_signal(c, 100.0), starting_cash=100_000, max_leverage=100, maker_fee_pct=0,
                          taker_fee_pct=0, slippage_pct=0, funding_pct_8h=0).run()["trades"]
    r = t.iloc[0]
    assert r["entry"] == 100.0 and r["entry_time"] == c.index[2]
    assert r["reason"] == "target" and r["r"] == pytest.approx(1.5)


def test_limit_no_target_on_fill_candle_but_stop_counts():
    # fill candle also spans the target: no target there. Next candle hits the stop -> -1R.
    c = candles([[100, 101, 100, 101], [101, 102.5, 99.9, 100.2], [100.2, 100.3, 98.5, 98.6],
                 [98.6, 98.6, 98.6, 98.6]])
    t = SessionBacktester(c, limit_signal(c, 100.0), starting_cash=100_000, max_leverage=100, maker_fee_pct=0,
                          taker_fee_pct=0, slippage_pct=0, funding_pct_8h=0).run()["trades"]
    assert t.iloc[0]["reason"] == "stop" and t.iloc[0]["r"] == pytest.approx(-1.0)


def test_limit_not_filled_is_skipped():
    c = candles([[100, 101, 100, 101], [101, 102, 100.5, 101.8], [101.8, 103, 101.5, 102.9],
                 [102.9, 103, 102.5, 102.6]])
    res = SessionBacktester(c, limit_signal(c, 100.0, until=c.index[3])).run()
    assert res["trades"].empty and res["skipped"]["reason"].iloc[0] == "limit not filled"


def test_single_target_exits_everything_without_break_even():
    # long 100, stop 99, one target at 3R = 103 (tp1_frac 1.0): reaches 102 then 103
    c = candles([[100, 100, 100, 100], [100, 102, 99.5, 101.5], [101.5, 103.2, 101, 103], [103, 103, 103, 103]])
    sig = signal(tp1_r=3.0, tp2_r=3.0, frac=1.0)
    t = engine(c, sig)
    assert t.iloc[0]["reason"] == "target" and t.iloc[0]["r"] == pytest.approx(3.0)
    # falls back to 99 after 2R: no break-even in single-target mode -> full stop
    c2 = candles([[100, 100, 100, 100], [100, 102, 99.5, 101.5], [101.5, 101.6, 98.9, 99], [99, 99, 99, 99]])
    t2 = engine(c2, sig)
    assert t2.iloc[0]["reason"] == "stop" and t2.iloc[0]["r"] == pytest.approx(-1.0)


# ---------------------------------------------------------------- Sessie H/L v7 port
from session_tools import session_hl  # noqa: E402


def _bars(start, n, price=100.0, freq="1h"):
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": price, "high": price + 1, "low": price - 1, "close": price}, index=idx)


def _get(lines, name, kind):
    return next((l for l in lines if l["name"] == name and l["kind"] == kind), None)


def test_session_hl_line_stops_where_price_breaks_it():
    b = _bars("2024-01-15 00:00", 48)                        # winter: London 08:00-14:30 UTC (NY opens)
    b.loc["2024-01-15 10:00", "high"] = 120                  # London high
    b.loc["2024-01-15 20:00", "high"] = 121                  # first candle through it, outside London
    ln = _get(session_hl(b.loc[:"2024-01-15 23:00"], tol_ticks=0), "london", "high")
    assert ln["price"] == 120 and ln["t1"] == pd.Timestamp("2024-01-15 10:00", tz="UTC")
    assert ln["t2"] == pd.Timestamp("2024-01-15 20:00", tz="UTC")


def test_session_hl_london_stops_at_new_york_open():
    b = _bars("2024-01-15 00:00", 24, freq="3min").reindex(
        pd.date_range("2024-01-15 00:00", "2024-01-15 23:57", freq="3min", tz="UTC")).ffill()
    b.loc["2024-01-15 14:30", "high"] = 130                  # first NY candle: not London any more
    b.loc["2024-01-15 14:27", "high"] = 110                  # last London candle
    lines = session_hl(b, tol_ticks=0)
    assert _get(lines, "london", "high")["price"] == 110
    assert _get(lines, "ny", "high")["price"] == 130


def test_session_hl_previous_day_and_priority():
    b = _bars("2024-01-14 00:00", 96)                              # 14 Jan only warms up (as in Pine)
    b.loc["2024-01-15", "high"] = 105.0                            # day before
    b.loc["2024-01-16 00:00":"2024-01-16 23:00", "high"] = 150.0   # previous day high
    b.loc["2024-01-16 15:00", "high"] = 150.1                      # New York high, within 2 ticks of it
    b.loc["2024-01-17", "high"] = 101                              # nothing breaks 150 today
    lines = session_hl(b.loc[:"2024-01-17 12:00"])
    assert _get(lines, "ny", "high")["price"] == 150.1
    assert _get(lines, "prev_day", "high") is None                # hidden: same price as New York
    assert _get(lines, "day_before", "high")["price"] == 105      # 15 Jan's high, not broken (17 Jan max 101)
