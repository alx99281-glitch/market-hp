"""Japan & Asia edition 2026-12-11: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-11 10:12 UTC, after the Asian closes)
and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + sector ETFs; last date 2026-12-10, does NOT include 12/11).
Reported values (TOPIX close, prime breadth, contributions, SQ, JGB yield) are cited in the edition JSON, not computed.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-11")
PREV = pd.Timestamp("2026-12-10")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-11.json"
out = {}

daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
intr = pd.read_parquet(D + "intraday_60m.parquet")
intr["date"] = pd.to_datetime(intr["date"], utc=True)
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jp["date"] = pd.to_datetime(jp["date"])
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jpc.index.max().date())


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def rets(t, frame=px):
    s = frame[t].dropna()
    r = (s.pct_change() * 100).dropna()
    return s, r[r.index >= START]


# ---------- 0. snapshot with sigma
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバレッジ", "1357.T": "日経ダブルインバース", "2558.T": "S&P500ETF(東証)", "JPY=X": "ドル円", "KRW=X": "ドルウォン",
       "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元", "NKD=F": "CME日経先物",
       "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "BTC-USD": "ビットコイン", "GC=F": "金先物", "NVDA": "エヌビディア",
       "^SOX": "SOX指数", "MU": "マイクロン", "SNDK": "サンディスク", "ORCL": "オラクル", "AVGO": "ブロードコム", "TSM": "TSMC ADR",
       "^GSPC": "S&P500", "^TNX": "米10年金利", "^VIX": "VIX", "ZN=F": "米10年債先物"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s, r = rets(t)
    if len(r) < 30:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    d = s.index[-1]
    prev = float(s.iloc[-2])
    hh, ll, oo = hi[t].get(d, np.nan), lo[t].get(d, np.nan), op[t].get(d, np.nan)
    snap[t] = dict(name=nm, date=str(d.date()), close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]),
                   sigma=r2(cur / sd), n_as_big_3y=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()), n_days=int(len(h)),
                   open_pct=r2((oo / prev - 1) * 100), high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                   from_3y_high=r2((s.iloc[-1] / s[s.index >= START].max() - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Asia split: AI/chip-heavy markets vs China / India / ASEAN
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^SET.BK", "^AXJO"]
RA = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in asia})
RA = RA[RA.index >= START]
out["asia_today"] = {c: dict(name=idx[c], d1=r2(RA[c].get(ASOF)), sigma=snap[c]["sigma"], n_as_big_3y=snap[c]["n_as_big_3y"])
                     for c in asia if c in snap}
# past days: Nikkei <= -3% AND KOSPI <= -3% AND Taiex <= -3% (same calendar date)
tri = RA[["^N225", "^KS11", "^TWII"]].dropna()
c3 = (tri <= -3).all(axis=1)
cases = tri[c3 & (tri.index < ASOF)]
nxt = {}
for c in ["^N225", "^KS11", "^TWII"]:
    s = px[c].dropna()
    f1, f5 = [], []
    for d in cases.index:
        i = s.index.get_loc(d)
        if i + 1 < len(s):
            f1.append((s.iloc[i + 1] / s.iloc[i] - 1) * 100)
        if i + 5 < len(s):
            f5.append((s.iloc[i + 5] / s.iloc[i] - 1) * 100)
    nxt[c] = dict(next1_median=r2(np.median(f1)) if f1 else None, next1_up=int(sum(x > 0 for x in f1)), n1=len(f1),
                  next5_median=r2(np.median(f5)) if f5 else None, next5_up=int(sum(x > 0 for x in f5)), n5=len(f5))
hk_in = RA[["^HSI", "^NSEI"]].reindex(cases.index)
out["triple_drop_days"] = dict(n_3y=int(len(cases)), dates=[str(d.date()) for d in cases.index],
                               rows=[[str(d.date())] + [r2(x) for x in tri.loc[d]] + [r2(hk_in.loc[d, "^HSI"]), r2(hk_in.loc[d, "^NSEI"])]
                                     for d in cases.index], after=nxt)
# Nifty up while all three fall >= 3%
out["nifty_up_on_triple_drop"] = int((hk_in["^NSEI"] > 0).sum())
# 20-day correlation of daily returns with Nikkei
w = RA.iloc[-61:-1]
out["corr60_with_n225"] = {c: r2(w[c].corr(w["^N225"])) for c in asia if c != "^N225"}

# ---------- 2. How the Nikkei fell: overnight (CME) vs open vs session
n225 = px["^N225"]
pc = float(n225.loc[PREV])
nkd = px["NKD=F"].dropna()
out["n225_day"] = dict(prev_close=r2(pc), open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]),
                       close=r2(n225.loc[ASOF]), chg=r2(n225.loc[ASOF] - pc), open_pct=snap["^N225"]["open_pct"],
                       low_pct=snap["^N225"]["low_pct"], cme_prev_us_close=r2(nkd.loc[PREV]), cme_gap_vs_cash=r2(nkd.loc[PREV] - pc),
                       cme_gap_pct=r2((nkd.loc[PREV] / pc - 1) * 100), cme_now=r2(nkd.iloc[-1]), cme_now_vs_close=r2(nkd.iloc[-1] - n225.loc[ASOF]))
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    pcl = float(jpc[t].loc[PREV])
    bd = b[dd == ASOF]
    path = [[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pcl - 1) * 100), r2((r.high / pcl - 1) * 100),
             r2((r.close / pcl - 1) * 100), int(r.volume)] for i, r in bd.iterrows()]
    total = path[-1][3]
    bars[t] = dict(prev_close=pcl, path=path, close_last_bar=total, share_first_hour=r2(path[0][3] / total * 100),
                   last_bar_vol_vs_day=r2(path[-1][4] / sum(p[4] for p in path[1:]) * 100))
    x = b[loc.hour >= 10].groupby(dd[loc.hour >= 10]).volume.sum()
    bars[t]["vol_ex9_vs_20d_median"] = r2(x.iloc[-1] / x.iloc[-21:-1].median())
out["bars"] = bars
# reported values
topix = {"2026-12-10": 3894.61, "2026-12-11": 3779.24}
out["nt"] = dict(today=round(float(n225.loc[ASOF]) / topix["2026-12-11"], 3), prev=round(pc / topix["2026-12-10"], 3),
                 topix_d1=r2((topix["2026-12-11"] / topix["2026-12-10"] - 1) * 100))
chg = float(n225.loc[ASOF] - pc)
out["contrib"] = dict(n225_chg=r2(chg), top2_reported=-696.0, rest=r2(chg + 696.0), top2_share_pct=r2(-696.0 / chg * 100))
# history: NT ratio change on big down days is not available (no TOPIX history); use 1321 vs 1306 daily gap instead
e = (jpc["1321.T"].pct_change() - jpc["1306.T"].pct_change()) * 100
nkdown = jpc["1321.T"].pct_change() * 100
big = e[(nkdown <= -3) & (e.index >= START)]
out["etf_gap_on_big_down_days"] = dict(n=int(len(big)), median_gap=r2(big.median()),
                                       today_gap_reported=r2(snap["^N225"]["d1"] - out["nt"]["topix_d1"]))

# ---------- 3. Did Japan sell more than the US night implied? Chips vs SOX
s_sox, r_sox = rets("^SOX")
pairs = {}
for t in ["8035.T", "6857.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW"]:
    s, r = rets(t)
    mp = {}
    for d in r.index:
        u = r_sox.index[r_sox.index < d]
        if len(u):
            mp[d] = float(r_sox.loc[u[-1]])
    A = pd.DataFrame(dict(y=r, x=pd.Series(mp))).dropna()
    fit = A.iloc[-251:-1]
    beta = float(np.cov(fit.y, fit.x)[0, 1] / fit.x.var())
    alpha = float(fit.y.mean() - beta * fit.x.mean())
    rs = A.y - (alpha + beta * A.x)
    rsd = float(rs.iloc[-251:-1].std())
    pairs[t] = dict(name=idx[t], d1=r2(A.y.iloc[-1]), sox_prev=r2(A.x.iloc[-1]), beta=r2(beta), expected=r2(alpha + beta * A.x.iloc[-1]),
                    resid=r2(rs.iloc[-1]), resid_sigma=r2(rs.iloc[-1] / rsd), resid_3d=r2(rs.iloc[-3:].sum()),
                    d3=r2((s.iloc[-1] / s.iloc[-4] - 1) * 100), from_3y_high=snap[t]["from_3y_high"])
out["chips_vs_sox"] = pairs
# Index level: Nikkei vs S&P500 overnight (same mapping)
s_sp, r_sp = rets("^GSPC")
s_n, r_n = rets("^N225")
mp = {}
for d in r_n.index:
    u = r_sp.index[r_sp.index < d]
    if len(u):
        mp[d] = float(r_sp.loc[u[-1]])
A = pd.DataFrame(dict(n=r_n, sp=pd.Series(mp))).dropna()
fit = A.iloc[-251:-1]
beta = float(np.cov(fit.n, fit.sp)[0, 1] / fit.sp.var())
alpha = float(fit.n.mean() - beta * fit.sp.mean())
cases_sp = A[(A.sp <= -2.5) & (A.index < ASOF)]
out["n225_vs_sp_prev"] = dict(beta=r2(beta), expected=r2(alpha + beta * A.sp.iloc[-1]), actual=r2(A.n.iloc[-1]), sp_prev=r2(A.sp.iloc[-1]),
                              n_sp_le_m2p5_3y=int(len(cases_sp)), nikkei_median_on_those=r2(cases_sp.n.median()),
                              rows=[[str(d.date()), r2(x.sp), r2(x.n)] for d, x in cases_sp.iterrows()])

# ---------- 4. Yen did not act as a haven; JGBs did (reported)
s_j, r_j = rets("JPY=X")
J = pd.DataFrame(dict(n=r_n, j=r_j)).dropna()
bd_ = J[(J.n <= -3) & (J.index < ASOF)]
out["yen_on_big_down_days"] = dict(n=int(len(bd_)), yen_stronger=int((bd_.j < 0).sum()), median_usdjpy=r2(bd_.j.median()),
                                   today_usdjpy=r2(J.j.iloc[-1]), rows=[[str(d.date()), r2(x.n), r2(x.j)] for d, x in bd_.iterrows()])
s3 = px["JPY=X"].dropna()
s3 = s3[s3.index >= START]
out["usdjpy_level"] = dict(today=r2(s3.iloc[-1]), n_days_higher_3y=int((s3.iloc[:-1] > s3.iloc[-1]).sum()), max_3y=r2(s3.max()),
                           max_date=str(s3.idxmax().date()), d21=snap["JPY=X"]["d21"])
# KRW / TWD on their big-down days
for t, fx in [("^KS11", "KRW=X"), ("^TWII", "TWD=X")]:
    s_i, r_i = rets(t)
    s_f, r_f = rets(fx)
    K = pd.DataFrame(dict(i=r_i, f=r_f)).dropna()
    kk = K[(K.i <= -3) & (K.index < ASOF)]
    out.setdefault("asia_fx_on_big_down_days", {})[fx] = dict(n=int(len(kk)), median_fx=r2(kk.f.median()), today=r2(K.f.iloc[-1]),
                                                             weaker_share=r2((kk.f > 0).mean() * 100) if len(kk) else None)

# ---------- 5. Defensive / bond ETFs today
out["etfs_today"] = {t: dict(name=idx[t], d1=snap[t]["d1"], sigma=snap[t]["sigma"]) for t in
                     ["2510.T", "1343.T", "1489.T", "2516.T", "1570.T", "1357.T", "1545.T", "2558.T", "3350.T"] if t in snap}

# ---------- 6. Week so far / level
for t in ["^N225", "^KS11", "^TWII"]:
    s = px[t].dropna()
    wk = s[s.index <= pd.Timestamp("2026-12-04")].iloc[-1]
    out.setdefault("week", {})[t] = dict(week_chg=r2((s.iloc[-1] / wk - 1) * 100), from_3y_high=snap[t]["from_3y_high"],
                                         d21=snap[t]["d21"])
s = n225.dropna()
lower = s[(s < s.loc[ASOF]) & (s.index < ASOF)]
out["n225_last_lower_close"] = str(lower.index[-1].date()) if len(lower) else None

# ---------- 7. Margin: buy-balance changes for key names (latest application date)
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("8035", "東京エレクトロン"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("9984", "ソフトバンクG"),
                 ("5803", "フジクラ"), ("5801", "古河電工"), ("9983", "ファーストリテ"), ("8411", "みずほFG"), ("7974", "任天堂")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (xx.pct_change() * 100).dropna()
    if len(ch) < 5:
        continue
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(ch.iloc[-1]), chg_3d=r2((xx.iloc[-1] / xx.iloc[-4] - 1) * 100))
out["margin_1d"] = mg
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()),
                                n_up=int((a["buy_shs"] > b["buy_shs"].reindex(a.index)).sum()),
                                n_down=int((a["buy_shs"] < b["buy_shs"].reindex(a.index)).sum()))

# ---------- 8. US overnight context
out["us_prev"] = {t: snap[t] for t in ["NVDA", "^SOX", "MU", "SNDK", "ORCL", "AVGO", "TSM", "^GSPC", "NQ=F", "ES=F", "^TNX", "^VIX", "NKD=F"] if t in snap}

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
