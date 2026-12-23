"""Patch /tmp/market-data/daily.parquet for the 2026-12-23 Japan & Asia edition.
The 10:12 UTC fetch (manually triggered) lacks the 2026-12-22 row for 155 tickers (incl. ^N225, ^KS11, ^TWII, ^HSI, ^SOX, ^GSPC).
Fill order (only for dates < 2026-12-23 that are missing): (1) the earlier market-data commit 4682f67 (01:46 UTC) for rows it has;
(2) for Asian indices, the 12/22 closes saved in insights/data/analysis/asia_2026-12-22.json (OHLC set to the close);
(3) ^N225 12/22 from daily-review/data/prices_jp.parquet. The original file is kept as daily_orig.parquet.
"""
import json, os, pandas as pd
D = "/tmp/market-data/"
if not os.path.exists(D + "daily_orig.parquet"):
    os.rename(D + "daily.parquet", D + "daily_orig.parquet")
b = pd.read_parquet(D + "daily_orig.parquet"); b["date"] = pd.to_datetime(b.date)
a = pd.read_parquet("/tmp/md_prev/daily.parquet"); a["date"] = pd.to_datetime(a.date)
a = a[a.date < "2026-12-23"]
key = set(zip(b.ticker, b.date))
add = a[[(t, d) not in key for t, d in zip(a.ticker, a.date)]]
rows = [add]
key |= set(zip(add.ticker, add.date))
snap = json.load(open("insights/data/analysis/asia_2026-12-22.json"))["snapshot"]
D22 = pd.Timestamp("2026-12-22")
extra = []
for t, v in snap.items():
    if (t, D22) not in key and t in set(b.ticker):
        c = v["close"]; extra.append(dict(date=D22, ticker=t, open=c, high=c, low=c, close=c, volume=float("nan")))
rows.append(pd.DataFrame(extra))
m = pd.concat([b] + rows, ignore_index=True).sort_values(["ticker", "date"])
m.to_parquet(D + "daily.parquet", index=False)
print("added from old commit:", len(add), sorted(add.ticker.unique()))
print("added from 12/22 edition:", [e["ticker"] for e in extra])
