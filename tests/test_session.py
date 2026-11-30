"""
Tests for the session strategies: session windows across daylight-saving changes,
the same-candle stop/target rule, and no lookahead in indicators and signals.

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
from strategies.london_orb import LondonORB, LondonORBParams  # noqa: E402
from strategies.ny_sweep import NYSweep, NYSweepParams  # noqa: E402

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


@pytest.fixture(scope="module")
def data():
    return add_indicators(synth())


def test_london_range_ends_at_ny_open_across_dst(data):
    """The S2 London range must stop at 09:30 New York, also in the weeks the US and UK are out of sync."""
    sig = NYSweep(NYSweepParams(invalidation="side", skip_fomc=False, news_filter=False)).analyze(data)
    assert len(sig) > 0
    for s in sig.itertuples():
        l0, l1 = at(s.day, "08:00", LONDON), at(s.day, "09:30", NEW_YORK)
        seg = data.loc[l0:l1 - pd.Timedelta("1ns")]
        assert s.lv_london_high == seg["high"].max()
        assert s.lv_london_low == seg["low"].min()
        assert l1 <= s.signal_time < at(s.day, "10:30", NEW_YORK)
        assert s.time_stop == at(s.day, "12:00", NEW_YORK)


def test_orb_windows(data):
    sig = LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, use_vwap=False, trend="none",
                                    skip_fomc=False)).analyze(data)
    assert len(sig) > 0
    for s in sig.itertuples():
        seg = data.loc[at(s.day, "08:00", LONDON):at(s.day, "08:30", LONDON) - pd.Timedelta("1ns")]
        assert len(seg) == 10
        assert s.lv_or_high == seg["high"].max() and s.lv_or_low == seg["low"].min()
        assert at(s.day, "08:30", LONDON) <= s.signal_time < at(s.day, "10:30", LONDON)
        assert s.time_stop == at(s.day, "11:00", LONDON)
        assert s.day.weekday() < 5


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


@pytest.mark.parametrize("strategy", [
    LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, skip_fomc=False)),
    NYSweep(NYSweepParams(invalidation="side", skip_fomc=False, news_filter=False)),
])
def test_signals_have_no_lookahead(strategy):
    """A signal must not change when all data after its time stop is removed (and indicators recomputed)."""
    df = synth(days=30, seed=5)
    full = strategy.analyze(add_indicators(df))
    assert len(full) > 0
    for s in full.head(6).itertuples():
        part = strategy.analyze(add_indicators(df.loc[:s.time_stop]))
        row = part[part["signal_time"] == s.signal_time]
        assert len(row) == 1
        for col in ("side", "stop", "tp1_level", "tp2_level"):
            a, b = getattr(s, col), row.iloc[0][col]
            assert (np.isnan(a) and np.isnan(b)) or a == b, col


def test_signal_uses_only_closed_candle():
    """Changing the candles after a signal candle does not move the signal (decision at its close)."""
    df = synth(days=30, seed=7)
    st = LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, skip_fomc=False))
    s = st.analyze(add_indicators(df)).iloc[0]
    df2 = df.copy()
    after = df2.index > s.signal_time
    df2.loc[after, ["open", "high", "low", "close"]] *= 1.05
    s2 = st.analyze(add_indicators(df2))
    assert s2.iloc[0]["signal_time"] == s.signal_time and s2.iloc[0]["side"] == s.side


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


@pytest.mark.parametrize("mode", ["asia", "pd", "either", "both"])
def test_breakout_also_breaks_asia_or_previous_day(data, mode):
    sig = LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, use_vwap=False, trend="none",
                                    level_break=mode, skip_fomc=False, trigger="confirm")).analyze(data)
    for s in sig.itertuples():
        close = data["close"].iloc[s.sig_i]
        side = s.side
        beyond = lambda lv: side * (close - lv) > 0
        asia = s.lv_asia_high if side == 1 else s.lv_asia_low
        pd_lv = s.lv_pd_high if side == 1 else s.lv_pd_low
        need = {"asia": beyond(asia), "pd": beyond(pd_lv), "either": beyond(asia) or beyond(pd_lv),
                "both": beyond(asia) and beyond(pd_lv)}[mode]
        assert need and beyond(s.lv_or_high if side == 1 else s.lv_or_low)
        # previous trading day = the UTC day before, Friday for a Monday
        prev = (pd.Timestamp(s.day) - pd.offsets.BDay(1)).tz_localize("UTC")
        day = data.loc[prev:prev + pd.Timedelta("1D") - pd.Timedelta("1ns")]
        assert s.lv_pd_high == day["high"].max() and s.lv_pd_low == day["low"].min()


def test_breakout_candle_strength(data):
    st = LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, use_vwap=False, trend="none", level_break="none",
                                   strength=1.5, skip_fomc=False, trigger="confirm"))
    sig = st.analyze(data)
    assert len(sig) > 0
    for s in sig.itertuples():
        j = data.index.get_loc(s.break_time)          # the breakout candle (signal = confirmation candle)
        rng = data["high"].iloc[j] - data["low"].iloc[j]
        assert rng >= 1.5 * data["atr_3m"].iloc[j - 1]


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


def test_confirmation_candle_opens_and_closes_beyond(data):
    st = LondonORB(LondonORBParams(atr_min=0.0, atr_max=99, use_vwap=False, trend="none", level_break="none",
                                   strength=0.0, confirm=1, skip_fomc=False, trigger="confirm"))
    sig = st.analyze(data)
    assert len(sig) > 0
    for s in sig.itertuples():
        b = data.index.get_loc(s.break_time)
        assert s.sig_i == b + 1
        line = s.lv_or_high if s.side == 1 else s.lv_or_low
        for col in ("open", "close"):
            assert s.side * (data[col].iloc[s.sig_i] - line) > 0
        assert s.side * (data["close"].iloc[b] - line) > 0


# ---------------------------------------------------------------- R-line trigger
from strategies.rline import RLineParams, decide  # noqa: E402


def arr(rows):
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def test_rline_fakeout_fades_the_break():
    # level 100. R = last red candle before B (index 1, open 99.5). B (2) trades above 100.
    # candle 3: red, closes 99.3 < R open 99.5 -> FADE short, stop = highest high since B + buffer.
    o, h, l, c = arr([[98, 99, 97.9, 98.9], [99.5, 99.6, 98.8, 99.0], [99.0, 100.6, 98.9, 100.2],
                      [100.2, 100.4, 99.1, 99.3], [99.3, 99.4, 98, 98.2]])
    d = decide(o, h, l, c, 2, 1, 100.0, 5, RLineParams(buffer=0.1))
    assert d["kind"] == "fade" and d["trade_side"] == -1 and d["dec_i"] == 3
    assert d["r_i"] == 1 and d["r_open"] == 99.5 and d["stop"] == pytest.approx(100.7)


def test_rline_hold_continues_the_break():
    # B (2) closes above 100; candle 3 green closes above 100 -> HOLD long at once, stop = R open - buffer
    o, h, l, c = arr([[98, 99, 97.9, 98.9], [99.5, 99.6, 98.8, 99.0], [99.0, 100.6, 98.9, 100.4],
                      [100.4, 101, 100.3, 100.9], [100.9, 101, 100.5, 100.6]])
    d = decide(o, h, l, c, 2, 1, 100.0, 5, RLineParams(buffer=0.1))
    assert d["kind"] == "hold" and d["trade_side"] == 1 and d["dec_i"] == 3
    assert d["stop"] == pytest.approx(99.4)


def test_rline_require_pullback_and_timeout():
    o, h, l, c = arr([[98, 99, 97.9, 98.9], [99.5, 99.6, 98.8, 99.0], [99.0, 100.6, 98.9, 100.4],
                      [100.4, 101, 100.3, 100.9], [100.9, 101, 100.2, 100.3], [100.3, 101.2, 100.2, 101.1],
                      [101.1, 101.3, 101.0, 101.2]])
    p = RLineParams(buffer=0.1, require_pullback=True)
    d = decide(o, h, l, c, 2, 1, 100.0, 7, p)
    assert d["kind"] == "hold" and d["dec_i"] == 5         # green at 3 ignored; red pullback at 4 first
    assert decide(o, h, l, c, 2, 1, 100.0, 7, RLineParams(buffer=0.1, require_pullback=True,
                                                          confirm_bars=2)) is None


def test_rline_short_side_mirror():
    # break of a LOW at 100: R = last green candle before B (open 100.5); a green candle closing
    # above 100.5 -> fade LONG
    o, h, l, c = arr([[102, 102.1, 101, 101.1], [100.5, 101.2, 100.4, 101.0], [101.0, 101.1, 99.4, 99.8],
                      [99.8, 100.9, 99.7, 100.8]])
    d = decide(o, h, l, c, 2, -1, 100.0, 4, RLineParams(buffer=0.1))
    assert d["kind"] == "fade" and d["trade_side"] == 1 and d["stop"] == pytest.approx(99.3)
