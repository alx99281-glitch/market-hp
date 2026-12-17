"""分析の視点 2026-12-18 号 (対象: 2026-12-17 NY引け)
1. S&P500 +3%以上の日が高値から-5%以下で起きた後(1950年代ではなく2000年以降、取得データ)
2. 時価総額加重と等加重の差(SPY-RSP)が大きい上昇日 = 狭い上昇の後
3. エヌビディア+10%以上の日、高値から-40%以下で起きた事例
4. マイクロン決算: 発表前の上昇幅と翌日(時間外-4〜5%報道)、日本の装置・メモリ株の連動
5. 米10年金利と株が同時に上がる日(株高・金利高)の頻度と2026年の株債相関
6. 12月のSQ(第3金曜)前後のS&P500の季節性
"""
import json
import numpy as np
import pandas as pd

OUT = "insights/data/analysis/2026-12-18.json"
ASOF = pd.Timestamp("2026-12-17")
d = pd.read_parquet("/tmp/market-data/daily.parquet")
d = d[d.date <= ASOF]
c = d.pivot(index="date", columns="ticker", values="close")
o = d.pivot(index="date", columns="ticker", values="open")
res = {}


def r2(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def fwd(s, i, k):
    return (s.iloc[i + k] / s.iloc[i] - 1) * 100 if i + k < len(s) else np.nan


def stats(v):
    v = pd.Series(v).dropna()
    return {"n": int(len(v)), "median": r2(v.median()), "mean": r2(v.mean()), "pos": int((v > 0).sum())}


# 直近の値
last = {}
for t in ["^GSPC", "^NDX", "^DJI", "RSP", "SPY", "QQQ", "^RUT", "^SOX", "NVDA", "MU", "AMD", "AVGO", "SNDK", "WDC", "STX",
          "ORCL", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "ANT", "CRWV", "^VIX", "^VIX3M", "^TNX", "^IRX", "^TYX", "JPY=X",
          "DX-Y.NYB", "CL=F", "BZ=F", "GC=F", "BTC-USD", "NKD=F", "TSM", "ASML", "ARM", "MRVL", "DELL", "HYG", "LQD", "TLT", "IBIT", "MSTR",
          "XLK", "XLE", "XLU", "XLP", "XLF", "XLV", "XLY", "XLI", "XLB", "XLRE", "XLC", "KRE", "IWM", "6857.T", "8035.T", "285A.T", "000660.KS"]:
    s = c[t].dropna()
    if len(s) < 2:
        continue
    chg = (s.iloc[-1] - s.iloc[-2]) if t in ("^TNX", "^IRX", "^TYX") else (s.iloc[-1] / s.iloc[-2] - 1) * 100
    last[t] = {"date": str(s.index[-1].date()), "close": r2(s.iloc[-1], 3), "chg": r2(chg, 3),
               "dd_from_252high": r2((s.iloc[-1] / s.iloc[-252:].max() - 1) * 100)}
res["last"] = last

# ---------- 1. S&P500 +3% 日 (高値から-5%以下) ----------
sp = c["^GSPC"].dropna()
sp = sp[sp.index >= "1990-01-01"]
r = sp.pct_change() * 100
hi = sp.cummax()
dd_prev = (sp.shift(1) / hi.shift(1) - 1) * 100
ev = []
for i in range(1, len(sp)):
    if r.iloc[i] >= 3 and dd_prev.iloc[i] <= -5:
        ev.append({"date": str(sp.index[i].date()), "ret": r2(r.iloc[i]), "dd_prev": r2(dd_prev.iloc[i]),
                   "f5": r2(fwd(sp, i, 5)), "f20": r2(fwd(sp, i, 20)), "f60": r2(fwd(sp, i, 60)),
                   "new_low_60": bool(sp.iloc[i + 1:i + 61].min() < sp.iloc[max(0, i - 60):i].min()) if i + 60 < len(sp) else None})
evdf = pd.DataFrame(ev)
allf20 = pd.Series([fwd(sp, i, 20) for i in range(len(sp))])
# 同じ局面(高値から-5%〜-15%)だけに限定
mild = evdf[(evdf.dd_prev > -15)]
res["sp3"] = {"events_all_n": len(evdf), "since": str(sp.index[0].date()),
              "all": {k: stats(evdf[k]) for k in ["f5", "f20", "f60"]},
              "mild_dd": {k: stats(mild[k]) for k in ["f5", "f20", "f60"]},
              "mild_events": mild.to_dict("records"),
              "base_f20": stats(allf20),
              "new_low_share_mild": r2(mild.new_low_60.dropna().mean() * 100) if len(mild) else None,
              "years": evdf.date.str[:4].value_counts().sort_index().to_dict()}

# ---------- 2. 時価総額加重と等加重 ----------
sr = c[["SPY", "RSP"]].dropna().pct_change() * 100
spread = sr["SPY"] - sr["RSP"]
spy = c["SPY"].dropna()
big = sr[(sr.SPY >= 2)]
rows = []
for dt in big.index:
    i = spy.index.get_loc(dt)
    rows.append({"date": str(dt.date()), "spy": r2(sr.SPY[dt]), "rsp": r2(sr.RSP[dt]), "ratio": r2(sr.RSP[dt] / sr.SPY[dt]),
                 "spy_f20": r2(fwd(spy, i, 20)), "rsp_f20": r2(fwd(c["RSP"].dropna(), c["RSP"].dropna().index.get_loc(dt), 20))})
bdf = pd.DataFrame(rows)
narrow = bdf[bdf.ratio <= 0.6]
broad = bdf[bdf.ratio > 0.9]
res["narrow"] = {"n_spy2": len(bdf), "today": rows[-1] if rows and rows[-1]["date"] == "2026-12-17" else None,
                 "n_ratio_le_0_6": len(narrow), "narrow_events": narrow.tail(12).to_dict("records"),
                 "narrow_f20": stats(narrow.spy_f20), "broad_f20": stats(broad.spy_f20), "all_f20": stats(bdf.spy_f20),
                 "rank_ratio": int((bdf.ratio <= bdf.ratio.iloc[-1]).sum()) if len(bdf) else None,
                 "since": str(sr.dropna().index[0].date())}
# 10/6以降の累積
since = c.loc["2026-10-06":, ["SPY", "RSP", "QQQ", "NVDA", "^SOX", "IWM"]]
res["since_1006"] = {k: r2((since[k].iloc[-1] / since[k].iloc[0] - 1) * 100) for k in since}

# ---------- 3. NVDA +10% 日 ----------
nv = c["NVDA"].dropna()
nr = nv.pct_change() * 100
nhi = nv.rolling(252, min_periods=60).max()
ndd = (nv.shift(1) / nhi.shift(1) - 1) * 100
ev = []
for i in range(1, len(nv)):
    if nr.iloc[i] >= 10:
        ev.append({"date": str(nv.index[i].date()), "ret": r2(nr.iloc[i]), "dd_prev": r2(ndd.iloc[i]),
                   "f5": r2(fwd(nv, i, 5)), "f20": r2(fwd(nv, i, 20)), "f60": r2(fwd(nv, i, 60)),
                   "gave_back_20": bool(nv.iloc[i + 1:i + 21].min() < nv.iloc[i - 1]) if i + 20 < len(nv) else None})
ndf = pd.DataFrame(ev)
deep = ndf[ndf.dd_prev <= -40]
res["nvda10"] = {"n": len(ndf), "since": str(nv.index[0].date()), "deep_n": len(deep), "deep": deep.to_dict("records"),
                 "deep_stats": {k: stats(deep[k]) for k in ["f5", "f20", "f60"]},
                 "all_stats": {k: stats(ndf[k]) for k in ["f5", "f20", "f60"]},
                 "deep_gave_back": int(deep.gave_back_20.dropna().sum()), "deep_gave_back_n": int(deep.gave_back_20.dropna().shape[0]),
                 "events_2025_2026": ndf[ndf.date >= "2025-01-01"].to_dict("records"),
                 "sigma250": r2(nr.iloc[-251:-1].std())}

# ---------- 4. マイクロン決算 ----------
earn = ["2023-09-27", "2023-12-20", "2024-03-20", "2024-06-26", "2024-09-25", "2024-12-18",
        "2025-03-20", "2025-06-25", "2025-09-23", "2025-12-17", "2026-03-18", "2026-06-24", "2026-09-30"]
mu = c["MU"].dropna()
rows = []
for e in earn:
    t = pd.Timestamp(e)
    i = mu.index.get_loc(t)
    rows.append({"report": e, "pre7": r2((mu.iloc[i] / mu.iloc[i - 7] - 1) * 100), "pre1": r2((mu.iloc[i] / mu.iloc[i - 1] - 1) * 100),
                 "next": r2(fwd(mu, i, 1)), "f5": r2(fwd(mu, i, 5)), "f20": r2(fwd(mu, i, 20))})
mdf = pd.DataFrame(rows)
i = mu.index.get_loc(ASOF)
res["mu"] = {"events": rows, "now_pre7": r2((mu.iloc[i] / mu.iloc[i - 7] - 1) * 100), "now_pre1": r2((mu.iloc[i] / mu.iloc[i - 1] - 1) * 100),
             "close": r2(mu.iloc[-1]), "from_1208": r2((mu.iloc[-1] / mu["2026-12-08"] - 1) * 100),
             "corr_pre7_next": r2(mdf.pre7.corr(mdf.next)), "max_pre7": r2(mdf.pre7.max()),
             "top_pre7": mdf.sort_values("pre7", ascending=False).head(4).to_dict("records")}
# 日本・韓国の連動 (MU 翌日リターンと 東京/ソウル 翌営業日)
asia = {}
for p in ["8035.T", "6857.T", "285A.T", "000660.KS"]:
    s = c[p].dropna()
    vals = []
    for e in earn:
        t = pd.Timestamp(e)
        after = s.index[s.index > t]
        prev = s.index[s.index <= t]
        if len(after) and len(prev):
            vals.append((s[after[0]] / s[prev[-1]] - 1) * 100)
        else:
            vals.append(np.nan)
    v = pd.Series(vals)
    asia[p] = {"same_sign": int((np.sign(v) == np.sign(mdf.next)).sum()), "n": int(v.notna().sum()),
               "when_mu_down_median": r2(v[mdf.next < 0].median()), "when_mu_down_n": int((mdf.next < 0).sum())}
res["mu_asia"] = asia

# ---------- 5. 株高・金利高 ----------
tnx = c["^TNX"].dropna()
both = pd.concat([sp.pct_change() * 100, tnx.diff() * 100], axis=1, keys=["sp", "y"]).dropna()
both = both[both.index >= "2000-01-01"]
yr = both.groupby(both.index.year).apply(lambda x: x.sp.corr(x.y))
res["stock_bond"] = {"today": {"sp": r2(both.sp.iloc[-1]), "y_bp": r2(both.y.iloc[-1])},
                     "corr_by_year": {int(k): r2(v) for k, v in yr.items()},
                     "corr_60d": r2(both.sp.iloc[-60:].corr(both.y.iloc[-60:])),
                     "big_up_days": {}}
bu = both[both.sp >= 2]
for per, sub in [("2000-2021", bu[bu.index < "2022-01-01"]), ("2022-2026", bu[bu.index >= "2022-01-01"]), ("2026", bu[bu.index >= "2026-01-01"])]:
    res["stock_bond"]["big_up_days"][per] = {"n": len(sub), "yield_up": int((sub.y > 0).sum()), "median_bp": r2(sub.y.median())}

# ---------- 6. 12月SQ(第3金曜)前後 ----------
rows = []
for y in range(2000, 2026):
    dec = sp[(sp.index.year == y) & (sp.index.month == 12)]
    fr = [x for x in dec.index if x.weekday() == 4 and 15 <= x.day <= 21]
    if not fr:
        continue
    f = fr[0]
    i = sp.index.get_loc(f)
    rows.append({"year": y, "opex": str(f.date()), "opex_day": r2((sp.iloc[i] / sp.iloc[i - 1] - 1) * 100),
                 "next_week": r2(fwd(sp, i, 5)), "to_yearend": r2((dec.iloc[-1] / sp.iloc[i] - 1) * 100)})
qdf = pd.DataFrame(rows)
res["dec_opex"] = {"rows": rows, "opex_day": stats(qdf.opex_day), "next_week": stats(qdf.next_week), "to_yearend": stats(qdf.to_yearend),
                   "base_5d": stats(pd.Series([fwd(sp[sp.index >= "2000-01-01"], i, 5) for i in range(len(sp[sp.index >= "2000-01-01"]))]))}
# 12/17までの月初来が-3%以下だった年
mtd = []
for y in range(2000, 2026):
    dec = sp[(sp.index.year == y) & (sp.index.month == 12)]
    nov_end = sp[sp.index < f"{y}-12-01"].iloc[-1]
    upto = dec[dec.index.day <= 17]
    if len(upto):
        mtd.append({"year": y, "mtd_17": r2((upto.iloc[-1] / nov_end - 1) * 100), "rest": r2((dec.iloc[-1] / upto.iloc[-1] - 1) * 100)})
res["dec_mtd"] = mtd
res["dec_mtd_now"] = r2((sp.iloc[-1] / sp[sp.index < "2026-12-01"].iloc[-1] - 1) * 100)

# FRED
f = pd.read_parquet("/tmp/market-data/fred.parquet")
res["fred_cols"] = list(f.columns)[:50]
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print("ok")
