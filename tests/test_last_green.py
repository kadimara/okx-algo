"""Tests for the last-green-candle reversal on hand-made 3m candles."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from last_green_reversal import LastGreenReversal, find_setups  # noqa: E402

FLAT = [(60000 + (5 if k % 2 else -5), 5, 5) for k in range(20)]        # quiet lead-in above the drop


def candles(steps, start=60000.0):
    """steps: (close, wick_up, wick_down); each candle opens at the previous close."""
    rows, c = [], start
    for cl, wu, wd in FLAT + steps:
        o, c = c, cl
        rows.append((o, max(o, c) + wu, min(o, c) - wd, c))
    idx = pd.date_range("2026-01-05", periods=len(rows), freq="3min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


N = len(FLAT)
DROP = [(59950, 10, 10), (59880, 10, 10),
        (59910, 20, 5),                     # G (index N+2): open 59,880, close 59,910, high 59,930
        (59850, 10, 10), (59790, 10, 15)]   # red, red


def test_screenshot_case_confirms_on_the_second_candle_above_the_wick():
    df = candles(DROP + [(59840, 10, 40),                       # green, wick = swing low 59,750
                         (59800, 10, 5), (59835, 5, 5),
                         (59940, 10, 5),                        # 1: closes above G's high (59,930)
                         (60010, 10, 5),                        # 2: green, above -> confirmed
                         (60050, 10, 5)])
    s = find_setups(df, level="high")
    assert len(s) == 1
    row = s.iloc[0]
    assert row.g_i == N + 2 and row.low_i == N + 5 and row.cross_i == N + 8 and row.confirm_i == N + 9
    assert row.level == 59930 and row.swing_low == 59750
    sig = LastGreenReversal(entry="open").analyze(df)
    assert sig.limit_price.iloc[0] == 59880 and sig.stop.iloc[0] < 59750


def test_red_candle_after_the_cross_kills_the_setup():
    df = candles(DROP + [(59840, 10, 40), (59800, 10, 5), (59835, 5, 5),
                         (59950, 10, 5),                        # 1
                         (59940, 10, 5),                        # red, still above the level
                         (60000, 10, 5), (60050, 10, 5)])
    assert find_setups(df, level="high").empty


def test_doji_after_the_cross_is_skipped():
    df = candles(DROP + [(59840, 10, 40), (59800, 10, 5), (59835, 5, 5),
                         (59950, 10, 5),                        # 1
                         (59950, 10, 10),                       # doji: ignored
                         (60000, 10, 5)])                       # 2: confirmed
    s = find_setups(df, level="high")
    assert len(s) == 1 and s.confirm_i.iloc[0] == N + 10


def test_wick_level_needs_more_than_the_body_level():
    df = candles(DROP + [(59840, 10, 40), (59800, 10, 5),
                         (59920, 5, 5),                         # above the body (59,910), under the wick (59,930)
                         (59925, 5, 5),                         # green, still under the wick
                         (59915, 5, 5)])                        # red
    assert len(find_setups(df, level="close")) == 1            # body: cross + green -> confirmed
    assert find_setups(df, level="high").empty                 # wick: never closed above it


def test_no_lookahead_setup_unchanged_when_later_candles_are_cut():
    steps = DROP + [(59840, 10, 40), (59800, 10, 5), (59835, 5, 5), (59940, 10, 5), (60010, 10, 5),
                    (59900, 5, 40), (59700, 5, 5), (59900, 5, 5)]
    full = find_setups(candles(steps))
    cut = find_setups(candles(steps[:10]))
    pd.testing.assert_frame_equal(full.iloc[:1], cut)
