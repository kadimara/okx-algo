"""Tests for the NY-open first move / sweep / continuation classifier."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ny_open_patterns import classify_day  # noqa: E402


def day(points):
    """points: (high, low) per candle; open of the first candle is 100."""
    idx = pd.date_range("2026-03-02 14:30", periods=len(points), freq="3min", tz="UTC")
    o = [100.0] + [(h + l) / 2 for h, l in points[:-1]]
    return pd.DataFrame({"open": o, "high": [p[0] for p in points], "low": [p[1] for p in points],
                         "close": [(h + l) / 2 for h, l in points]}, index=idx)


def test_up_sweep_up():
    d = day([(100.1, 99.9), (100.4, 100.0), (100.5, 100.2), (100.2, 99.7), (100.3, 99.95), (100.8, 100.2)])
    r = classify_day(d, 0.2)
    assert r["pattern"] == "up-sweep-up" and r["first_ext"] == 100.5 and r["swept_level"] == 99.9


def test_up_sweep_without_new_high_is_a_reversal():
    d = day([(100.1, 99.9), (100.4, 100.0), (100.2, 99.6), (100.0, 99.3), (100.3, 99.8)])
    assert classify_day(d, 0.2)["pattern"] == "up-sweep"


def test_up_only():
    d = day([(100.1, 99.9), (100.4, 100.0), (100.3, 100.0), (100.9, 100.2)])
    assert classify_day(d, 0.2)["pattern"] == "up only"


def test_down_sweep_down_mirrored():
    d = day([(100.1, 99.9), (100.0, 99.6), (100.0, 99.5), (100.3, 99.8), (100.0, 99.6), (99.6, 99.2)])
    assert classify_day(d, 0.2)["pattern"] == "down-sweep-down"


def test_continuation_not_counted_on_the_sweep_candle():
    d = day([(100.1, 99.9), (100.4, 100.0), (100.6, 99.8)])   # sweeps the low and makes a new high at once
    assert classify_day(d, 0.2)["pattern"] == "up-sweep"
