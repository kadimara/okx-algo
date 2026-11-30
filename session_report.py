"""
Reporting for SessionBacktester results: summary stats, breakdowns, trade log (UTC + CET), trade plots.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from session_tools import CET

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def longest_losing_streak(r: np.ndarray) -> int:
    best = cur = 0
    for x in r:
        cur = cur + 1 if x < 0 else 0
        best = max(best, cur)
    return best


def stats(res: dict, start=None, end=None) -> dict:
    """Summary of one run. Sharpe = annualised (sqrt 252) on daily returns over all weekdays.
    Without compounding, returns and drawdown are measured against the starting balance."""
    t = res["trades"]
    cash0 = res["cash0"]
    start = start or res["period"][0]
    end = end or res["period"][1]
    if t.empty:
        return {"trades": 0}
    r = t["r"].to_numpy()
    pnl = t["pnl"].to_numpy()
    eq = cash0 + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[cash0], eq]))[1:]
    days = pd.date_range(pd.Timestamp(start).tz_convert(CET).date(), pd.Timestamp(end).tz_convert(CET).date(), freq="B")
    daily = pd.Series(0.0, index=days.date)
    exit_day = pd.to_datetime(t["exit_time"]).dt.tz_convert(CET).dt.date
    for d, p in zip(exit_day, pnl):
        if d in daily.index:
            daily[d] += p
    if res.get("compound"):
        eq_d = cash0 + daily.cumsum()
        ret_d = daily / eq_d.shift(1).fillna(cash0)
        max_dd = (eq / peak - 1).min()
    else:                                          # fixed sizing: returns and drawdown vs the starting balance
        ret_d = daily / cash0
        max_dd = ((eq - peak) / cash0).min()
    months = max(len(days) / 21.7, 1e-9)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "trades": len(t),
        "per_month": len(t) / months,
        "win": (pnl > 0).mean(),
        "avg_r": r.mean(),                         # expectancy in R per trade
        "exp_usd": pnl.mean(),                     # expectancy in USDT per trade
        "total_r": r.sum(),
        "pf": gains / losses if losses else np.nan,
        "return": eq[-1] / cash0 - 1,
        "max_dd": max_dd,
        "sharpe": ret_d.mean() / ret_d.std() * np.sqrt(252) if ret_d.std() > 0 else np.nan,
        "lose_streak": longest_losing_streak(pnl),
        "tp1_hit": t["tp1_hit"].mean(),
        "avg_stop_pct": t["stop_pct"].mean(),
        "contracts_1": (t["contracts"] == 1).mean(),
    }


def fmt_stats(s: dict) -> str:
    if not s.get("trades"):
        return "0 trades"
    return (f"{s['trades']} trades ({s['per_month']:.1f}/mo) | win {s['win']:.0%} | avg {s['avg_r']:+.3f}R "
            f"| exp {s['exp_usd']:+.1f} USDT | total {s['total_r']:+.1f}R | PF {s['pf']:.2f} | "
            f"ret {s['return']:+.1%} | maxDD {s['max_dd']:.1%} | Sharpe {s['sharpe']:.2f} | "
            f"lose streak {s['lose_streak']}")


def breakdown(t: pd.DataFrame, atr_edges=None) -> dict:
    """Tables by weekday, side, ATR regime (terciles of ATR % of price, or given edges), exit reason."""
    if t.empty:
        return {}
    t = t.copy()
    t["weekday"] = pd.Categorical(pd.to_datetime(t["entry_time"]).dt.tz_convert(CET).dt.dayofweek.map(
        dict(enumerate(WEEKDAYS))), WEEKDAYS[:5], ordered=True)
    edges = atr_edges if atr_edges is not None else np.nanquantile(t["atr_pct"], [1 / 3, 2 / 3])
    t["atr_regime"] = pd.cut(t["atr_pct"], [-np.inf, edges[0], edges[1], np.inf],
                             labels=[f"low <{edges[0]:.2f}%", "mid", f"high >{edges[1]:.2f}%"])
    agg = lambda g: pd.Series({"n": int(len(g)), "win%": round((g["pnl"] > 0).mean() * 100),
                               "avgR": round(g["r"].mean(), 3), "totR": round(g["r"].sum(), 1)}, dtype=object)
    out = {}
    for col in ("strategy", "weekday", "side", "atr_regime", "reason"):
        if col == "strategy" and t["strategy"].nunique() < 2:
            continue
        out[col] = t.groupby(col, observed=True).apply(agg, include_groups=False)
    out["year"] = t.groupby(pd.to_datetime(t["entry_time"]).dt.year).apply(agg, include_groups=False)
    return out


def trade_log(t: pd.DataFrame) -> pd.DataFrame:
    """Trade list with entry / exit times in UTC and CET (Europe/Amsterdam)."""
    if t.empty:
        return t
    log = t.copy()
    for col in ("entry_time", "exit_time", "signal_time"):
        ts = pd.to_datetime(log[col])
        log[f"{col}_utc"] = ts.dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M")
        log[f"{col}_cet"] = ts.dt.tz_convert(CET).dt.strftime("%Y-%m-%d %H:%M")
    keep = ["strategy", "side", "entry_time_utc", "entry_time_cet", "exit_time_utc", "exit_time_cet",
            "entry", "stop", "tp1", "target", "exit", "reason", "tp1_hit", "contracts", "qty", "pnl",
            "fees", "funding", "r", "planned_r", "stop_pct", "atr_pct", "leverage"]
    return log[keep].round(4)


def plot_trade(df: pd.DataFrame, sig: dict, trade: dict, path: Path, title: str):
    """3m candles from the start of the levels to the time stop, with the levels and the trade."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = pd.Timestamp(sig["plot_from"])
    b = pd.Timestamp(sig["time_stop"]) + pd.Timedelta("15min")
    seg = df.loc[a:b]
    x = np.arange(len(seg))
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=110)
    up = seg["close"] >= seg["open"]
    for col, m in (("#2a9d8f", up), ("#e76f51", ~up)):
        ax.vlines(x[m], seg["low"][m], seg["high"][m], color=col, lw=0.7)
        ax.bar(x[m], (seg["close"] - seg["open"])[m].abs().clip(lower=1e-6), bottom=seg[["open", "close"]].min(axis=1)[m],
               width=0.7, color=col, lw=0)

    def xi(t):
        return int(np.searchsorted(seg.index.as_unit("ns").asi8, pd.Timestamp(t).value))

    styles = {"or_high": ("#264653", "-"), "or_low": ("#264653", "-"), "asia_high": ("#8d99ae", "--"),
              "asia_low": ("#8d99ae", "--"), "london_high": ("#264653", "-"), "london_low": ("#264653", "-"),
              "london_mid": ("#8d99ae", ":")}
    for k, v in sig.items():
        if k.startswith("lv_") and k[3:] in styles and np.isfinite(v):
            colr, ls = styles[k[3:]]
            ax.axhline(v, color=colr, ls=ls, lw=1)
            ax.text(0, v, " " + k[3:].replace("_", " "), va="bottom", fontsize=8, color=colr)
    e0, e1 = xi(trade["entry_time"]), xi(trade["exit_time"])
    for lvl, colr, lab in ((trade["entry"], "#1d3557", "entry"), (trade["stop"], "#e63946", "stop"),
                           (trade["tp1"], "#52b788", "TP1"), (trade["target"], "#2d6a4f", "target")):
        ax.hlines(lvl, e0, max(e1, e0 + 3), color=colr, lw=1.6)
        ax.text(max(e1, e0 + 3), lvl, f" {lab} {lvl:,.0f}", va="center", fontsize=8, color=colr)
    ax.axvline(e0, color="#1d3557", lw=0.8, ls=":")
    ax.axvline(e1, color="#6c757d", lw=0.8, ls=":")
    ticks = x[::max(1, len(x) // 10)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([seg.index[i].tz_convert(CET).strftime("%H:%M") for i in ticks], fontsize=8)
    ax.set_xlabel("time (CET / Europe/Amsterdam)")
    ax.set_title(f"{title}\n{trade['side']} | exit {trade['reason']} | {trade['r']:+.2f}R", fontsize=10)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
