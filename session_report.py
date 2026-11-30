"""
Reporting for SessionBacktester results: summary stats, breakdowns, trade log (UTC + CET), trade plots.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from session_tools import CET, NEW_YORK, bar_length, session_hl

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
    t["setup"] = t["setup"].where(t["setup"] != t["strategy"], "-")
    for col in ("strategy", "setup", "weekday", "side", "atr_regime", "reason"):
        if col in ("strategy", "setup") and t[col].nunique() < 2:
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
              "london_mid": ("#8d99ae", ":"),
              "pd_high": ("#bc6c25", "-."), "pd_low": ("#bc6c25", "-.")}
    for k, v in sig.items():
        if k.startswith("lv_") and k[3:] in styles and np.isfinite(v):
            colr, ls = styles[k[3:]]
            ax.axhline(v, color=colr, ls=ls, lw=1)
            ax.text(0, v, " " + k[3:].replace("_", " "), va="bottom", fontsize=8, color=colr)
    e0, e1 = xi(trade["entry_time"]), xi(trade["exit_time"])
    for lvl, colr, lab in ((trade["entry"], "#1d3557", "entry"), (trade["stop"], "#e63946", "stop"),
                           (trade["tp1"], "#52b788", "TP1"), (trade["target"], "#2d6a4f", "target")):
        if lab == "TP1" and np.isclose(lvl, trade["target"]):      # single target: one line only
            continue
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


def _draw_candles(ax, seg, width=0.7):
    x = np.arange(len(seg))
    up = (seg["close"] >= seg["open"]).to_numpy()
    lo, hi = seg["low"].to_numpy(), seg["high"].to_numpy()
    body_lo = seg[["open", "close"]].min(axis=1).to_numpy()
    body = (seg["close"] - seg["open"]).abs().clip(lower=1e-6).to_numpy()
    for colr, m in (("#2a9d8f", up), ("#e76f51", ~up)):
        ax.vlines(x[m], lo[m], hi[m], color=colr, lw=0.8)
        ax.bar(x[m], body[m], bottom=body_lo[m], width=width, color=colr, lw=0)
    return x


def _time_ticks(ax, seg, n=8, fmt="%d %b %H:%M"):
    x = np.arange(len(seg))
    ticks = x[::max(1, len(x) // n)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([seg.index[i].tz_convert(CET).strftime(fmt) for i in ticks], fontsize=7, rotation=0)


def plot_trade_htf(df, sig: dict, trade: dict, path: Path, title: str,
                   htf=(("1h", 7, "1D"),), ema_len: int = 20, widths=(2, 3), trend_col: str = "sma_h"):
    """Left (40%): one panel per (rule, days back, time after the trade day) in htf, default the 1h of the
    last 7 days with the 14-day SMA used by S1. Right (60%): the 3m trade with its levels.
    The shaded part of the HTF charts is after the entry (hindsight, for reference only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    entry_t, exit_t = pd.Timestamp(trade["entry_time"]), pd.Timestamp(trade["exit_time"])
    day_end = pd.Timestamp(sig["time_stop"]).tz_convert(CET).normalize() + pd.Timedelta("1D")
    fig = plt.figure(figsize=(20, 7.5), dpi=110)
    gs = fig.add_gridspec(len(htf), 2, width_ratios=list(widths), hspace=0.3, wspace=0.1)
    ax3 = fig.add_subplot(gs[:, 1])
    hax = [fig.add_subplot(gs[i, 0]) for i in range(len(htf))]

    # ---- 3m trade chart
    seg = df.loc[pd.Timestamp(sig["plot_from"]):pd.Timestamp(sig["time_stop"]) + pd.Timedelta("15min")]
    _draw_candles(ax3, seg)
    xi = lambda s, t: int(np.searchsorted(s.index.as_unit("ns").asi8, pd.Timestamp(t).value))
    styles = {"or_high": ("#264653", "-"), "or_low": ("#264653", "-"), "asia_high": ("#8d99ae", "--"),
              "asia_low": ("#8d99ae", "--"), "london_high": ("#264653", "-"), "london_low": ("#264653", "-"),
              "london_mid": ("#8d99ae", ":"),
              "pd_high": ("#bc6c25", "-."), "pd_low": ("#bc6c25", "-.")}
    levels = {k[3:]: v for k, v in sig.items() if k.startswith("lv_") and k[3:] in styles and np.isfinite(v)}
    if sig.get("level_break") in (None, "none", "asia"):     # previous-day levels only when the strategy uses them
        levels = {k: v for k, v in levels.items() if not k.startswith("pd_")}
    for k, v in levels.items():
        colr, ls = styles[k]
        ax3.axhline(v, color=colr, ls=ls, lw=1)
        ax3.text(0, v, " " + k.replace("_", " "), va="bottom", fontsize=8, color=colr)
    e0, e1 = xi(seg, entry_t), xi(seg, exit_t)
    for lvl, colr, lab in ((trade["entry"], "#1d3557", "entry"), (trade["stop"], "#e63946", "stop"),
                           (trade["tp1"], "#52b788", "TP1"), (trade["target"], "#2d6a4f", "target")):
        if lab == "TP1" and np.isclose(lvl, trade["target"]):      # single target: one line only
            continue
        ax3.hlines(lvl, e0, max(e1, e0 + 3), color=colr, lw=1.6)
        ax3.text(max(e1, e0 + 3), lvl, f" {lab} {lvl:,.0f}", va="center", fontsize=8, color=colr)
    ax3.axvline(e0, color="#1d3557", lw=0.8, ls=":")
    ax3.axvline(e1, color="#6c757d", lw=0.8, ls=":")
    _time_ticks(ax3, seg, 10, "%H:%M")
    ax3.set_title("3m - the trade (times CET)", fontsize=9, loc="left")
    ax3.grid(alpha=0.2)

    # ---- 1h and 4h context
    for ax, (rule, days, after) in zip(hax, htf):
        start = day_end - pd.Timedelta(days=days)
        stop_t = day_end + pd.Timedelta(after)
        bars = df.loc[start:stop_t - pd.Timedelta("1ns")].resample(rule).agg(agg).dropna()
        x = _draw_candles(ax, bars, 0.65)
        if rule == "1h":
            labels = {"sma_h": "SMA 336h (14 days)", "sma_d": "SMA 14 daily closes", "ema_1h": "EMA20 1h"}
            if trend_col in df:                  # the S1 trend line, as known at each hour's close
                line = df.loc[start:stop_t - pd.Timedelta("1ns"), trend_col].resample("1h").last().reindex(bars.index)
                ax.plot(x, line.to_numpy(), color="#6d597a", lw=1.3, label=labels.get(trend_col, trend_col),
                        drawstyle="steps-post" if trend_col == "sma_d" else "default")
            ax.legend(loc="upper left", fontsize=7, frameon=False)
        ie = xi(bars, entry_t.floor(rule))
        ax.axvspan(ie - 0.5, len(bars) - 0.5, color="#adb5bd", alpha=0.18, lw=0)
        side_up = trade["side"] == "long"
        ax.scatter([ie], [trade["entry"]], marker="^" if side_up else "v", s=90, zorder=5,
                   color="#1d3557", edgecolor="white")
        for k in ("or_high", "or_low", "london_high", "london_low"):
            if k in levels:
                ax.hlines(levels[k], max(0, ie - (24 if rule == "1h" else 6)), len(bars) - 1,
                          color="#264653", lw=0.9, ls="-")
        ax.hlines(trade["stop"], ie, len(bars) - 1, color="#e63946", lw=0.9)
        ax.hlines(trade["target"], ie, len(bars) - 1, color="#2d6a4f", lw=0.9)
        _time_ticks(ax, bars, 6, "%d %b" if rule == "4h" else "%a %d %H:%M")
        ax.set_title(f"{rule} - last {days} days (shaded = after the entry)", fontsize=9, loc="left")
        ax.grid(alpha=0.2)
    fig.suptitle(f"{title}\n{trade['side']} | exit {trade['reason']} | {trade['r']:+.2f}R", fontsize=11)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# Sessie H/L colours as in TradingView; its white lines are dark here (white background)
SESSION_HL_STYLE = {"ny": ("#4caf50", "-", 1.0, "New York"), "london": ("#ff9800", "-", 1.0, "London"),
                    "tokyo": ("#2196f3", "-", 1.0, "Tokyo"), "prev_day": ("#212529", "--", 1.0, "previous day"),
                    "day_before": ("#212529", ":", 0.5, "day before")}


def _draw_session_hl(ax, seg: pd.DataFrame, lines: list):
    """Draw session_hl() lines on a candle chart whose x is the bar position in seg."""
    ylim = ax.get_ylim()                                 # like TradingView: lines don't rescale the chart
    t = seg.index.as_unit("ns").asi8
    right = len(seg) - 0.5
    seen = set()
    for ln in lines:
        x1 = max(-0.5, float(np.searchsorted(t, ln["t1"].value)))
        x2 = right if ln["t2"] is None else float(np.searchsorted(t, ln["t2"].value))
        if ln["t2"] is not None and ln["t2"] < seg.index[0]:
            continue                                     # broken before this chart starts
        colr, ls, alpha, label = SESSION_HL_STYLE[ln["name"]]
        on_screen = ylim[0] <= ln["price"] <= ylim[1]
        ax.hlines(ln["price"], x1, max(x2, x1 + 0.5), color=colr, ls=ls, lw=1.8, alpha=alpha, zorder=4,
                  label=f"{label} H/L" if on_screen and ln["name"] not in seen else None)
        if on_screen:
            seen.add(ln["name"])
    ax.set_ylim(ylim)


def plot_btc_view(df: pd.DataFrame, path: Path, end=None, h1_days: int = 7, m3_hours: int = 12,
                  title: str = "BTC-USDT perp", show_session_hl: bool = True):
    """Two BTC charts side by side. Left (40%): 1h candles of the last h1_days, with EMA20 1h and the
    SMA 336h when present; the shaded part is the window shown on the right. Right (60%): 3m candles of
    the last m3_hours, with the session VWAP when present. end = last time shown (default: last candle).
    show_session_hl: the "Sessie H/L v7" lines on both charts, each worked out on that chart's own candles
    (as TradingView does), using the history in df before the window.
    Returns the image size and, per chart ("h1", "m3"), the plot area in image pixels (from the top-left)
    with the prices at its top and bottom edge, so a click on the PNG can be turned into a price."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    end = df.index[-1] if end is None else pd.Timestamp(end)
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    m3_start = end - pd.Timedelta(hours=m3_hours)
    df = df.loc[:end]

    fig = plt.figure(figsize=(20, 7.5), dpi=110)
    gs = fig.add_gridspec(1, 2, width_ratios=[2, 3], wspace=0.08, left=0.035, right=0.955, top=0.9, bottom=0.07)
    ax1, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    # ---- left: 1h
    h1 = df.loc[end - pd.Timedelta(days=h1_days):end]
    bars = h1.resample("1h").agg(agg).dropna()
    x = _draw_candles(ax1, bars, 0.65)
    for col, colr, lab in (("ema_1h", "#f4a261", "EMA20 1h"), ("sma_h", "#6d597a", "SMA 336h (14 days)")):
        if col in df:
            line = h1[col].resample("1h").last().reindex(bars.index)
            ax1.plot(x, line.to_numpy(), color=colr, lw=1.3, label=lab)
    if show_session_hl:
        _draw_session_hl(ax1, bars, session_hl(df.resample("1h").agg(agg).dropna()))
    i0 = int(np.searchsorted(bars.index.as_unit("ns").asi8, m3_start.floor("1h").value))
    ax1.axvspan(i0 - 0.5, len(bars) - 0.5, color="#adb5bd", alpha=0.2, lw=0)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="upper left", fontsize=7, frameon=False)
    _time_ticks(ax1, bars, 6, "%a %d %H:%M")
    ax1.set_title(f"1h - last {h1_days} days (shaded = 3m window)", fontsize=9, loc="left")
    ax1.grid(alpha=0.2)

    # ---- right: 3m
    seg = df.loc[m3_start:end]
    x = _draw_candles(ax3, seg)
    if "vwap" in df:
        ax3.plot(x, seg["vwap"].to_numpy(), color="#457b9d", lw=1.2, label="VWAP (00:00 UTC)")
    if show_session_hl:
        _draw_session_hl(ax3, seg, session_hl(df.loc[end - pd.Timedelta(days=4):]))
    if ax3.get_legend_handles_labels()[0]:
        ax3.legend(loc="upper left", fontsize=7, frameon=False)
    last = seg["close"].iloc[-1]
    ax3.axhline(last, color="#1d3557", lw=0.7, ls=":")
    ax3.text(len(seg) - 1, last, f" {last:,.1f}", va="center", fontsize=8, color="#1d3557")
    ax3.yaxis.tick_right()
    _time_ticks(ax3, seg, 10, "%H:%M")
    ax3.set_title(f"3m - last {m3_hours} hours", fontsize=9, loc="left")
    ax3.grid(alpha=0.2)

    now = end + bar_length(df)                           # close of the last candle shown
    fig.suptitle(f"{title} | {now.tz_convert(CET):%a %d %b %Y %H:%M} CET ({now.tz_convert(NEW_YORK):%H:%M} New York)"
                 " | times CET", fontsize=11)
    fig.savefig(path)                                    # fixed layout: the pixel map below stays exact
    w, h = fig.canvas.get_width_height()
    axes = {}
    for name, ax in (("h1", ax1), ("m3", ax3)):
        bb = ax.get_window_extent()
        lo, hi = ax.get_ylim()
        axes[name] = {"left": bb.x0, "right": bb.x1, "top": h - bb.y1, "bottom": h - bb.y0,
                      "price_top": hi, "price_bottom": lo}
    plt.close(fig)
    return {"width": w, "height": h, "axes": axes, "last_close": float(seg["close"].iloc[-1]),
            "time": now.isoformat()}
