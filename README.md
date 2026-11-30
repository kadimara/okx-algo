# OKX BTC session backtesting

A clean base for backtesting intraday BTC strategies on 3-minute candles of the OKX BTC-USDT perpetual.
There are no strategies yet: this is the toolkit to build and test them.

```
download_data.py       download / extend OKX perpetual candles into data/ (default BTC, 3m)
market_data.py         paged OKX candle download (closed candles only)
session_tools.py       session times per timezone (London, New York, CET; daylight saving handled),
                       data loading, indicators without lookahead: session VWAP, daily ATR,
                       1h EMA, 14-day SMA (daily and 336h), 3m ATR; FOMC / CPI / NFP calendar
session_backtester.py  engine: executes a signals table (market or limit entry, stop, partial or
                       single target, break-even, time stop, whole contracts, leverage cap,
                       fees / slippage / funding, daily trade and loss limits)
btc_chart.py           BTC chart: 1h left (40% width), 3m right (60% width), PNG, with the
                       "Sessie H/L v7" lines (Tokyo / London / New York, previous day high / low)
session_report.py      stats (win rate, avg R, profit factor, max DD, Sharpe, losing streak),
                       breakdowns, trade log in UTC + CET, trade charts (1h context + 3m trade)
econ_calendar.csv      FOMC / CPI / NFP dates (CPI / NFP after June 2026 still to add)
tests/                 session windows across DST, no lookahead, engine fill / exit rules
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python download_data.py           # data/BTC-USDT-SWAP_3m.csv
python -m pytest tests -q
```

## Writing a strategy

A strategy is a class with `analyze(df) -> signals` that reads the 3m candles plus indicators
(`session_tools.add_indicators(load_3m())`) and returns one row per trade idea, decided at a candle's
close. The columns the engine reads are listed at the top of `session_backtester.py`. Then:

```python
from session_tools import add_indicators, load_3m
from session_backtester import SessionBacktester
from session_report import stats, fmt_stats

df = add_indicators(load_3m())
signals = MyStrategy().analyze(df)
res = SessionBacktester(df, signals).run()
print(fmt_stats(stats(res)))
```

Default costs: maker 0.02%, taker 0.05%, slippage 0.02% on market fills, funding 0.01% per 8h;
1% risk per trade on 0.1 BTC contracts, max 2x leverage. The old strategies and research are in the
git history (commit a4dd881).
