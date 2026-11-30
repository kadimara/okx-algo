"""
Futures backtest engine for the intraday session strategies (S1 London ORB, S2 NY sweep).

Extends FuturesBacktester (same fee / slippage / funding model and Trade record) with
what those strategies need:
  - market entries: a signal at candle i's close fills at candle i+1's open (+ slippage, taker fee)
  - limit entries (signal has a limit_price and limit_until): a resting order from candle i+1 on;
    a buy fills when the low reaches the price (at the open if it opened below), a sell when the
    high does (limit_through: price must trade that many USD beyond it, for queue risk); maker fee,
    no slippage; cancelled if not filled before limit_until. On the fill
    candle the stop can be hit, the targets not (we can't know whether they came before the fill)
  - a partial exit at TP1 (tp1_frac; 1.0 = one single target, no break-even), then the stop moves to break-even (the entry fill)
    from the NEXT candle on: inside one candle we can't know the order of the moves
  - a final target, and a time stop per trade (market exit at the close of the last candle
    before the time stop)
  - sizing: risk_pct of equity (compound=True) or of the starting balance (compound=False,
    default, so every run trades the same signals) / stop distance, in whole contracts of contract_size BTC,
    capped at max_leverage x equity; a trade that rounds to 0 contracts is skipped
  - account rules per day (Amsterdam date): at most max_trades_day trades, none after
    max_losses_day losing trades
  - one position at a time (the two strategies' windows never overlap)

Per candle, in this order:
  1. stop (initial or break-even): if the candle reaches it, the rest exits there (open on a gap).
     Stop and a target in the same candle -> the stop counts first (pessimistic).
  2. TP1, then the final target in the same candle if it also reaches that.
  3. funding for each 00:00/08:00/16:00 UTC crossed inside the candle (longs pay).
Fees: market entry, stops and the time stop are taker + slippage; TP1 / target are maker (limit).
Targets are allowed on the fill candle: a market fill happens at the open, before the candle's range.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from futures_backtester import FUNDING_MS, FuturesBacktester, Trade
from session_tools import CET


@dataclass
class SessionTrade(Trade):
    strategy: str = ""
    contracts: int = 0
    tp1: float = float("nan")
    tp1_hit: bool = False
    atr_pct: float = float("nan")      # 14-day ATR in % of the entry (regime)
    signal_time: pd.Timestamp = None


class SessionBacktester(FuturesBacktester):
    def __init__(self, candles: pd.DataFrame, signals: pd.DataFrame, starting_cash: float = 10_000,
                 risk_pct: float = 1.0, contract_size: float = 0.1, max_leverage: float = 2.0,
                 maker_fee_pct: float = 0.02, taker_fee_pct: float = 0.05, slippage_pct: float = 0.02,
                 funding_pct_8h: float = 0.01, max_trades_day: int = 2, max_losses_day: int = 2,
                 compound: bool = False, limit_through: float = 0.0, min_risk_pct: float = 0.10,
                 strategy_name: str = ""):
        super().__init__(candles, candles, starting_cash=starting_cash, risk_pct=risk_pct,
                         maker_fee_pct=maker_fee_pct, taker_fee_pct=taker_fee_pct,
                         slippage_pct=slippage_pct, funding_pct_8h=funding_pct_8h,
                         be_after_r=0.0, strategy_name=strategy_name)
        self.signals = signals.sort_values("signal_time").reset_index(drop=True) if len(signals) else signals
        self.contract = contract_size
        self.max_lev = max_leverage
        self.max_trades_day, self.max_losses_day = max_trades_day, max_losses_day
        self.compound = compound
        self.min_risk = min_risk_pct / 100            # skip a trade whose stop is closer than this
        self.limit_through = limit_through          # USD price must trade beyond a limit to count as filled

    def run(self) -> dict:
        c = self.candles
        times = c.index
        tn = times.as_unit("ns").asi8
        bar_ms = int(np.median(np.diff(tn)) // 1_000_000)
        t_ms = tn // 1_000_000
        o, h, l, cl = (c[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        cash = self.cash0
        trades, skipped = [], []
        busy_until = -1
        per_day = {}                               # Amsterdam date -> [trades, losses]

        for s in self.signals.itertuples(index=False):
            i, side = int(s.sig_i), int(s.side)
            long = side == 1
            e = i + 1
            last = int(np.searchsorted(tn, pd.Timestamp(s.time_stop).value)) - 1
            lim = getattr(s, "limit_price", np.nan)
            is_limit = lim is not None and np.isfinite(lim)
            reason = None
            if is_limit:                               # resting limit order: first candle that trades through it
                until = min(last, int(np.searchsorted(tn, pd.Timestamp(s.limit_until).value)) - 1)
                lt = self.limit_through
                touch = (l[e:until + 1] <= lim - lt) if long else (h[e:until + 1] >= lim + lt)
                hits = np.flatnonzero(touch)
                if len(hits):
                    e = e + int(hits[0])
                else:
                    reason = "limit not filled"
            if reason:
                pass
            elif e >= len(c) or last < e:
                reason = "no candles after the signal"
            elif e <= busy_until:
                reason = "position open"
            day = times[e].tz_convert(CET).date() if e < len(c) else None
            cnt = per_day.setdefault(day, [0, 0])
            if reason is None and cnt[0] >= self.max_trades_day:
                reason = "daily trade limit"
            elif reason is None and cnt[1] >= self.max_losses_day:
                reason = "daily loss limit"
            if reason:
                skipped.append({"strategy": s.strategy, "signal_time": s.signal_time, "reason": reason})
                continue

            if is_limit:
                fill = min(o[e], lim) if long else max(o[e], lim)
            else:
                fill = o[e] * (1 + self.slip if long else 1 - self.slip)
            risk = side * (fill - s.stop)
            tp1 = s.tp1_level if np.isfinite(s.tp1_level) else fill + side * s.tp1_r * risk
            cands = []
            if np.isfinite(s.tp2_r):
                cands.append(fill + side * s.tp2_r * risk)
            if np.isfinite(s.tp2_level) and side * (s.tp2_level - tp1) > 0:
                cands.append(s.tp2_level)
            if risk <= 0:
                reason = "entry beyond the stop"
            elif risk / fill < self.min_risk:
                reason = "stop too close"
            elif side * (tp1 - fill) <= 0:
                reason = "entry beyond TP1"
            elif not cands and s.tp1_frac < 1:
                reason = "no final target beyond TP1"
            if reason:
                skipped.append({"strategy": s.strategy, "signal_time": s.signal_time, "reason": reason})
                continue
            tp2 = tp1 if s.tp1_frac >= 1 else min(cands, key=lambda x: side * (x - fill))

            size_on = cash if self.compound else self.cash0
            n = math.floor(size_on * self.risk / risk / self.contract + 1e-9)
            n = min(n, math.floor(size_on * self.max_lev / (fill * self.contract) + 1e-9))
            if n <= 0:
                skipped.append({"strategy": s.strategy, "signal_time": s.signal_time, "reason": "size 0 contracts"})
                continue
            qty = n * self.contract
            n1 = math.floor(n * s.tp1_frac + 1e-9)        # contracts closed at TP1 (0 with 1 contract)

            fees = qty * fill * (self.maker if is_limit else self.taker)
            gross = funding = 0.0
            rem = qty
            stop, be_next, tp1_hit = s.stop, False, False
            exit_px, exit_j, why = None, last, "time"

            def hit(level, k):
                return h[k] >= level if long else l[k] <= level

            for k in range(e, last + 1):
                if be_next:
                    stop, be_next = fill, False
                # 1) stop first
                if (l[k] <= stop) if long else (h[k] >= stop):
                    gap = (o[k] <= stop) if long else (o[k] >= stop)
                    px = (o[k] if gap else stop) * (1 - self.slip if long else 1 + self.slip)
                    gross += side * rem * (px - fill)
                    fees += rem * px * self.taker
                    exit_px, exit_j, why = px, k, "break-even" if tp1_hit else "stop"
                    rem = 0.0
                    break
                # 2) TP1, then the final target (not on a limit order's fill candle)
                if is_limit and k == e:
                    pass
                elif not tp1_hit and hit(tp1, k):
                    gap = (o[k] >= tp1) if long else (o[k] <= tp1)
                    px = o[k] if gap else tp1
                    q1 = n1 * self.contract
                    gross += side * q1 * (px - fill)
                    fees += q1 * px * self.maker
                    rem -= q1
                    tp1_hit, be_next = True, True
                    if rem <= 1e-12:                      # single target: everything closed at TP1
                        exit_px, exit_j, why = px, k, "target"
                        rem = 0.0
                        break
                if tp1_hit and hit(tp2, k) and not (is_limit and k == e):
                    gap = (o[k] >= tp2) if long else (o[k] <= tp2)
                    px = o[k] if gap else tp2
                    gross += side * rem * (px - fill)
                    fees += rem * px * self.maker
                    exit_px, exit_j, why = px, k, "target"
                    rem = 0.0
                    break
                # 3) funding
                n_f = (t_ms[k] + bar_ms - 1) // FUNDING_MS - (t_ms[k] - 1) // FUNDING_MS
                if n_f:
                    funding += side * rem * o[k] * self.funding * n_f
            if rem > 0:                                   # time stop at the close of the last candle
                px = cl[last] * (1 - self.slip if long else 1 + self.slip)
                gross += side * rem * (px - fill)
                fees += rem * px * self.taker
                exit_px, exit_j, why = px, last, "time"

            pnl = gross - fees - funding
            cash += pnl
            r = pnl / (qty * risk)
            busy_until = exit_j
            cnt[0] += 1
            cnt[1] += pnl < 0
            trades.append(SessionTrade(
                "long" if long else "short", times[e], fill, s.stop, tp2,
                times[exit_j] + pd.Timedelta(milliseconds=bar_ms) if why == "time" else times[exit_j],
                exit_px, why, qty, pnl, fees, funding, r,
                planned_r=side * (tp2 - fill) / risk, stop_pct=risk / fill * 100,
                leverage=qty * fill / (cash - pnl), strategy=s.strategy,
                setup=k if isinstance(k := getattr(s, "kind", None), str) else s.strategy,
                contracts=n, tp1=tp1, tp1_hit=tp1_hit, atr_pct=s.atr_d / fill * 100,
                signal_time=s.signal_time))

        tdf = pd.DataFrame([asdict(t) for t in trades])
        return {"strategy": self.name, "trades": tdf, "skipped": pd.DataFrame(skipped),
                "cash0": self.cash0, "final": cash, "compound": self.compound,
                "period": (self.candles.index[0], self.candles.index[-1])}
