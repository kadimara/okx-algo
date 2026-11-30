"""
Backtest the two BTC session strategies on 3m OKX perpetual candles.

  S1 London opening range breakout   (strategies/london_orb.py)
  S2 New York open sweep and reverse (strategies/ny_sweep.py)

Runs: S1, S2 and both combined; parameter sweep; VWAP/EMA filters on/off; a 70/30
in-sample / out-of-sample split (tuning on in-sample only); a rerun with doubled costs;
trade log (UTC + CET) and 3 sample plots per strategy. Everything goes to ./results/.

  python run_backtest_session.py
  python run_backtest_session.py --data data/BTC-USDT-SWAP_3m.csv --cash 10000 --risk 1
"""
import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from session_backtester import SessionBacktester
from session_report import breakdown, fmt_stats, plot_trade, stats, trade_log
from session_tools import add_indicators, load_3m, load_calendar
from strategies.london_orb import LondonORB, LondonORBParams
from strategies.ny_sweep import NYSweep, NYSweepParams
from strategies.rline import RLineParams

OUT = Path("results")
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/BTC-USDT-SWAP_3m.csv")
    ap.add_argument("--calendar", default="research/econ_calendar.csv")
    ap.add_argument("--cash", type=float, default=10_000)
    ap.add_argument("--risk", type=float, default=1.0, help="%% of equity risked per trade")
    ap.add_argument("--contract", type=float, default=0.1, help="BTC per contract (Micro BTC = 0.1)")
    ap.add_argument("--max-leverage", type=float, default=2.0)
    ap.add_argument("--maker-fee", type=float, default=0.02, help="%% on TP1 / target (limit)")
    ap.add_argument("--taker-fee", type=float, default=0.05, help="%% on entry, stops, time stop")
    ap.add_argument("--slippage", type=float, default=0.02, help="%% on market fills")
    ap.add_argument("--funding", type=float, default=0.01, help="%% per 8h; longs pay")
    ap.add_argument("--limit-through", type=float, default=0.0,
                    help="USD price must trade beyond a limit entry to count as filled (queue risk)")
    ap.add_argument("--min-risk", type=float, default=0.10,
                    help="skip trades whose stop is closer than this %% of the entry (costs would dominate)")
    ap.add_argument("--compound", action="store_true", help="size on current equity instead of the starting balance")
    ap.add_argument("--split", type=float, default=0.7, help="in-sample share of the period")
    ap.add_argument("--min-is-trades", type=int, default=40, help="a tuned setting needs this many in-sample trades")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "session_plots").mkdir(exist_ok=True)

    df = add_indicators(load_3m(args.data))
    cal = load_calendar(args.calendar)
    t0, t1 = df.index[0], df.index[-1]
    split = t0 + (t1 - t0) * args.split
    costs = dict(maker_fee_pct=args.maker_fee, taker_fee_pct=args.taker_fee,
                 slippage_pct=args.slippage, funding_pct_8h=args.funding)
    base = dict(starting_cash=args.cash, risk_pct=args.risk, contract_size=args.contract,
                max_leverage=args.max_leverage, compound=args.compound, limit_through=args.limit_through,
                min_risk_pct=args.min_risk)

    def run(sig, a=None, b=None, cost_mult=1.0, name=""):
        if len(sig):
            sig = sig[(sig["signal_time"] >= (a or t0)) & (sig["signal_time"] < (b or t1 + pd.Timedelta("1D")))]
        c = {k: v * cost_mult for k, v in costs.items()}
        res = SessionBacktester(df, sig, strategy_name=name, **base, **c).run()
        res["stats"] = stats(res, a or t0, b or t1)
        return res

    say(f"Data: {t0:%Y-%m-%d %H:%M} -> {t1:%Y-%m-%d %H:%M} UTC, {len(df):,} 3m candles (OKX BTC-USDT perp)")
    say(f"Account {args.cash:,.0f} USDT, risk {args.risk}%/trade, {args.contract} BTC/contract, "
        f"max lev {args.max_leverage}x | fees maker {args.maker_fee}% taker {args.taker_fee}% "
        f"slip {args.slippage}% funding {args.funding}%/8h | sizing on "
        f"{'current equity' if args.compound else 'the starting balance (no compounding)'}")

    s1, s2 = LondonORB(calendar=cal), NYSweep(calendar=cal)
    sig1, sig2 = s1.analyze(df), s2.analyze(df)
    sig_all = pd.concat([sig1, sig2], ignore_index=True)

    # ---------- 1. main runs ----------
    say("\n" + "=" * 110 + "\n1. MAIN RUNS (default parameters, full period)\n" + "=" * 110)
    main_res = {}
    for label, sig in ((s1.describe(), sig1), (s2.describe(), sig2), ("Combined S1 + S2", sig_all)):
        res = run(sig, name=label)
        main_res[label] = res
        st = res["stats"]
        say(f"\n--- {label}\n  {fmt_stats(st)}")
        if st.get("trades"):
            say(f"  TP1 reached {st['tp1_hit']:.0%} | avg stop {st['avg_stop_pct']:.2f}% | "
                f"trades with 1 contract (no partial possible) {st['contracts_1']:.0%}")
        if len(res["skipped"]):
            say("  skipped signals: " + ", ".join(f"{k} {v}" for k, v in res["skipped"]["reason"].value_counts().items()))
        for name, tab in breakdown(res["trades"]).items():
            say(f"\n  by {name}:\n" + "\n".join("    " + ln for ln in tab.to_string().splitlines()))
    say("\nNote: each strategy trades at most once a day and their windows never overlap, so the account rules "
        "(max 2 trades/day, stop after 2 losses) cannot bind in the combined run.")

    comb = main_res["Combined S1 + S2"]["trades"]
    trade_log(comb).to_csv(OUT / "session_trades.csv", index=False)
    if len(main_res["Combined S1 + S2"]["skipped"]):
        main_res["Combined S1 + S2"]["skipped"].to_csv(OUT / "session_skipped.csv", index=False)

    # ---------- 1b. R-line trigger: fade vs hold ----------
    say("\n" + "=" * 110 + "\n1b. R-LINE TRIGGER: FADE (against the break) vs HOLD (with the break), reported separately\n"
        + "=" * 110)
    say("Columns per kind: trades, win %, avg R, total R, profit factor (R), OOS avg R (from the 70/30 split).")
    rl_rows = []
    variants = [("S1", vf) for vf in (True, False)] + [("S2", None)]
    for (strat, filt), bars, hm, pb in itertools.product(variants, (3, 5, 10),
                                                         ("close_beyond_level", "any_same_color_candle"),
                                                         (False, True)):
        rp = RLineParams(confirm_bars=bars, hold_mode=hm, require_pullback=pb)
        if strat == "S1":
            sg = LondonORB(replace(s1.p, trigger="rline", rline=rp, use_vwap=filt,
                                   trend=s1.p.trend if filt else "none"), cal).analyze(df)
        else:
            sg = NYSweep(replace(s2.p, trigger="rline", rline=rp), cal).analyze(df)
        tr = run(sg)["trades"]
        row = {"strategy": strat + (" filters on" if filt else " no filters" if filt is False else ""),
               "bars": bars, "hold_mode": "level" if hm == "close_beyond_level" else "any",
               "pullback": pb}
        for kind in ("fade", "hold"):
            k = tr[tr["setup"] == kind] if len(tr) else tr
            ko = k[pd.to_datetime(k["entry_time"]) >= split] if len(k) else k
            r = k["r"].to_numpy() if len(k) else np.zeros(0)
            row.update({f"{kind} n": len(r),
                        f"{kind} win%": round((r > 0).mean() * 100) if len(r) else np.nan,
                        f"{kind} avgR": round(r.mean(), 3) if len(r) else np.nan,
                        f"{kind} totR": round(r.sum(), 1),
                        f"{kind} pf": round(r[r > 0].sum() / -r[r < 0].sum(), 2) if (r < 0).any() else np.nan,
                        f"{kind} oosR": round(ko["r"].mean(), 3) if len(ko) else np.nan})
        rl_rows.append(row)
    rl = pd.DataFrame(rl_rows)
    rl.to_csv(OUT / "session_rline.csv", index=False)
    for strat in rl["strategy"].unique():
        say(f"\n  {strat}:\n" + "\n".join("    " + ln for ln in rl[rl["strategy"] == strat].drop(columns="strategy")
                                            .to_string(index=False).splitlines()))

    # ---------- 2. parameter sweep ----------
    say("\n" + "=" * 110 + "\n2. PARAMETER SWEEP (full period; S1: OR length x ATR bounds x take-profit R)\n" + "=" * 110)
    rows = []
    grid1 = list(itertools.product((15, 30, 45), (0.05, 0.10, 0.15), (0.30, 0.40, 0.60), (2.0, 3.0, 4.0)))
    sigs1 = {}
    for orm, amin, amax, tr in grid1:
        p = replace(s1.p, or_minutes=orm, atr_min=amin, atr_max=amax, target_r=tr)
        sigs1[(orm, amin, amax, tr)] = LondonORB(p, cal).analyze(df)
        st = run(sigs1[(orm, amin, amax, tr)])["stats"]
        rows.append({"or_min": orm, "atr_min": amin, "atr_max": amax, "target_r": tr, **_short(st)})
    sw1 = pd.DataFrame(rows)
    sw1.to_csv(OUT / "session_sweep_s1.csv", index=False)
    say(f"S1: {len(sw1)} settings | positive avg R: {(sw1['avg_r'] > 0).sum()} | "
        f"median avg R {sw1['avg_r'].median():+.3f} | best {sw1['avg_r'].max():+.3f} | worst {sw1['avg_r'].min():+.3f}")
    for col in ("or_min", "atr_min", "atr_max", "target_r"):
        g = sw1.groupby(col)[["trades", "avg_r", "total_r"]].mean().round(3)
        say(f"\n  mean over the other parameters, by {col}:\n" + "\n".join("    " + ln for ln in g.to_string().splitlines()))
    say("\n  top 8 by avg R:\n" + "\n".join("    " + ln for ln in sw1.sort_values("avg_r", ascending=False)
                                              .head(8).to_string(index=False).splitlines()))

    rows = []
    grid2 = list(itertools.product((0.0, 20.0, 50.0, 100.0), ("day", "side"), (0.5, 1.0)))
    sigs2 = {}
    for buf, inv, frac in grid2:
        p = replace(s2.p, buffer=buf, invalidation=inv, tp1_frac=frac)
        sigs2[(buf, inv, frac)] = NYSweep(p, cal).analyze(df)
        st = run(sigs2[(buf, inv, frac)])["stats"]
        rows.append({"buffer": buf, "invalidation": inv, "tp1_frac": frac, **_short(st)})
    sw2 = pd.DataFrame(rows)
    sw2.to_csv(OUT / "session_sweep_s2.csv", index=False)
    say("\nS2 (buffer x invalidation x share closed at the London mid; 1.0 = all out at the mid):\n"
        + "\n".join("    " + ln for ln in sw2.to_string(index=False).splitlines()))

    # ---------- 3. filters on / off ----------
    say("\n" + "=" * 110 + "\n3. S1 ENTRY TYPE AND VWAP / TREND FILTERS (full period, other parameters default)\n" + "=" * 110)
    for cf in (0, 1, 2):
        sig_c = LondonORB(replace(s1.p, confirm=cf), cal).analyze(df)
        st, st_oos = run(sig_c)["stats"], run(sig_c, split, t1)["stats"]
        say(f"  confirm {cf} candle(s) open+close beyond: {fmt_stats(st)} | OOS avg {st_oos.get('avg_r', float('nan')):+.3f}R")
    for k, on, fb in itertools.product((0.0, 1.0, 1.5, 2.0), ("range", "body"), (True, False)):
        if k == 0 and (on == "body" or not fb):
            continue
        sig_k = LondonORB(replace(s1.p, strength=k, strength_on=on, first_break_only=fb), cal).analyze(df)
        st, st_oos = run(sig_k)["stats"], run(sig_k, split, t1)["stats"]
        say(f"  strength {k:g}x {on:<5} {'first break only ' if fb else 'first strong break'}: "
            f"{fmt_stats(st)} | OOS avg {st_oos.get('avg_r', float('nan')):+.3f}R")
    for lb in ("none", "asia", "pd", "either", "both"):
        st = run(LondonORB(replace(s1.p, level_break=lb), cal).analyze(df))["stats"]
        st_oos = run(LondonORB(replace(s1.p, level_break=lb), cal).analyze(df), split, t1)["stats"]
        say(f"  break {lb:<6}: {fmt_stats(st)} | OOS avg {st_oos.get('avg_r', float('nan')):+.3f}R")
    for ent in ("limit", "market"):
        st = run(LondonORB(replace(s1.p, entry=ent), cal).analyze(df))["stats"]
        say(f"  {ent:<6} entry: {fmt_stats(st)}")
    sig_lim = LondonORB(replace(s1.p, entry="limit"), cal).analyze(df)
    for x in (0, 5, 10, 25, 50):
        res = SessionBacktester(df, sig_lim, **{**base, "limit_through": x}, **costs).run()
        say(f"  limit, price must trade ${x:>2} through the line: {fmt_stats(stats(res, t0, t1))}")
    say("  (rest: entry type as default)")
    for vw, tr, fb in itertools.product((True, False), ("sma_h", "sma_d", "ema_1h", "none"), (True, False)):
        p = replace(s1.p, use_vwap=vw, trend=tr, first_break_only=fb)
        st = run(LondonORB(p, cal).analyze(df))["stats"]
        say(f"  vwap {'on ' if vw else 'off'} trend {tr:<6} "
            f"{'first break only' if fb else 'first passing break'}: {fmt_stats(st)}")

    # ---------- 4. in-sample / out-of-sample ----------
    say("\n" + "=" * 110 + f"\n4. IN-SAMPLE / OUT-OF-SAMPLE: IS {t0:%Y-%m-%d} -> {split:%Y-%m-%d}, "
        f"OOS {split:%Y-%m-%d} -> {t1:%Y-%m-%d}\n" + "=" * 110)
    say(f"Tuning picks the highest in-sample avg R with at least {args.min_is_trades} in-sample trades; "
        "OOS data is not used for the choice.")
    best = {}
    for label, sigs, keys in (("S1", sigs1, ("or_min", "atr_min", "atr_max", "target_r")),
                              ("S2", sigs2, ("buffer", "invalidation", "tp1_frac"))):
        scored = []
        for k, sig in sigs.items():
            st = run(sig, t0, split)["stats"]
            if st.get("trades", 0) >= args.min_is_trades:
                scored.append((st["avg_r"], k, st))
        scored.sort(key=lambda x: x[0], reverse=True)
        _, k, st_is = scored[0]
        st_oos = run(sigs[k], split, t1)["stats"]
        dflt = (30, 0.10, 0.40, 3.0) if label == "S1" else (20.0, "day", 0.5)
        best[label] = sigs[k]
        say(f"\n{label} tuned on IS: {dict(zip(keys, k))}")
        say(f"  IS : {fmt_stats(st_is)}")
        say(f"  OOS: {fmt_stats(st_oos)}")
        say(f"{label} default {dict(zip(keys, dflt))}")
        say(f"  IS : {fmt_stats(run(sigs[dflt], t0, split)['stats'])}")
        say(f"  OOS: {fmt_stats(run(sigs[dflt], split, t1)['stats'])}")
        pos_is = sum(1 for x in scored if x[0] > 0)
        say(f"  {pos_is} of {len(scored)} {label} settings have positive IS avg R")
    tuned_all = pd.concat([best["S1"], best["S2"]], ignore_index=True)
    say(f"\nCombined tuned S1 + S2  IS : {fmt_stats(run(tuned_all, t0, split)['stats'])}")
    say(f"Combined tuned S1 + S2  OOS: {fmt_stats(run(tuned_all, split, t1)['stats'])}")

    # ---------- 5. doubled costs ----------
    say("\n" + "=" * 110 + "\n5. COSTS DOUBLED (fees, slippage, funding x2; default parameters)\n" + "=" * 110)
    for label, sig in ((s1.describe(), sig1), (s2.describe(), sig2), ("Combined S1 + S2", sig_all)):
        say(f"  {label}\n    1x: {fmt_stats(main_res[label]['stats'])}\n    2x: {fmt_stats(run(sig, cost_mult=2.0)['stats'])}")
    say("  Zero-cost reference (shows the raw edge before costs):")
    for label, sig in (("S1", sig1), ("S2", sig2)):
        say(f"    {label} 0x: {fmt_stats(run(sig, cost_mult=0.0)['stats'])}")

    # ---------- 6. sample plots ----------
    rng = np.random.default_rng(7)
    for label, sig, tag in ((s1.describe(), sig1, "s1"), (s2.describe(), sig2, "s2")):
        t = main_res[label]["trades"]
        picks = []
        for reasons in (("target",), ("stop",), ("break-even", "time")):
            pool = t[t["reason"].isin(reasons)]
            if len(pool):
                picks.append(pool.iloc[int(rng.integers(len(pool)))])
        by_time = sig.set_index("signal_time")
        for n, tr in enumerate(picks, 1):
            sg = by_time.loc[tr["signal_time"]].to_dict()
            path = OUT / "session_plots" / f"{tag}_{n}_{tr['reason']}.png"
            plot_trade(df, sg, tr.to_dict(), path,
                       f"{label} | {pd.Timestamp(tr['entry_time']).tz_convert('Europe/Amsterdam'):%a %Y-%m-%d %H:%M} CET")
    (OUT / "session_report.txt").write_text("\n".join(LINES) + "\n")
    say(f"\nSaved in ./results/: session_report.txt, session_trades.csv, session_sweep_s1.csv, "
        f"session_sweep_s2.csv, session_plots/")


def _short(st: dict) -> dict:
    if not st.get("trades"):
        return {"trades": 0, "win": np.nan, "avg_r": np.nan, "total_r": 0.0, "pf": np.nan, "max_dd": np.nan}
    return {"trades": st["trades"], "win": round(st["win"], 3), "avg_r": round(st["avg_r"], 3),
            "total_r": round(st["total_r"], 1), "pf": round(st["pf"], 2), "max_dd": round(st["max_dd"], 3)}


if __name__ == "__main__":
    main()
