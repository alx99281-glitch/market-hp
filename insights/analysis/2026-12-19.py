"""分析の視点 2026-12-19 号(対象: 2026-12-18 金 の米国市場)
データ: /tmp/market-data/daily.parquet (GitHub Actions 取得、22:18 UTC 反映)
出力: insights/data/analysis/2026-12-19.json
"""
import json
import numpy as np
import pandas as pd

ASOF = pd.Timestamp("2026-12-18")
d = pd.read_parquet("/tmp/market-data/daily.parquet")
c = d.pivot(index="date", columns="ticker", values="close").sort_index()
v = d.pivot(index="date", columns="ticker", values="volume").sort_index()
c = c[c.index <= ASOF]
v = v[v.index <= ASOF]
# 米国の取引日だけ残す(他市場の日付の空行を除く)
us_days = c["SPY"].dropna().index
cu = c.loc[us_days]
vu = v.loc[us_days]


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def fwd(s, i, n):
    if i + n >= len(s):
        return np.nan
    return (s.iloc[i + n] / s.iloc[i] - 1) * 100


def stats(x):
    x = pd.Series(x).dropna()
    return {"n": int(len(x)), "median": r2(x.median()) if len(x) else None,
            "up": int((x > 0).sum()), "mean": r2(x.mean()) if len(x) else None}


res = {"asof": str(ASOF.date())}

# ---------- 1. マイクロン: 好決算で下落、メモリと演算の乖離 ----------
earn = ["2023-09-27", "2023-12-20", "2024-03-20", "2024-06-26", "2024-09-25", "2024-12-18",
        "2025-03-20", "2025-06-25", "2025-09-23", "2025-12-17", "2026-03-18", "2026-06-24", "2026-09-30"]
mu = c["MU"].dropna()
sox = c["^SOX"].dropna()
rows = []
for e in earn:
    i = mu.index.get_loc(pd.Timestamp(e))
    rows.append({"report": e, "next": r2(fwd(mu, i, 1)),
                 "next_vs_sox": r2(fwd(mu, i, 1) - fwd(sox, sox.index.get_loc(mu.index[i]), 1)),
                 "f20_from_next": r2(fwd(mu, i + 1, 20)), "f60_from_next": r2(fwd(mu, i + 1, 60))})
edf = pd.DataFrame(rows)
neg = edf[edf.next < 0]
pos = edf[edf.next > 0]
mr = mu.pct_change() * 100
sr = sox.pct_change() * 100
today_mu = mr.loc[ASOF]
sig = mr.iloc[-251:-1].std()
peak = mu[mu.index >= "2026-01-01"].max()
peak_d = mu[mu.index >= "2026-01-01"].idxmax()
# MU -5%以下 かつ SOX プラスの日(2000年以降)
both = pd.DataFrame({"mu": mr, "sox": sr}).dropna()
cond = both[(both.mu <= -5) & (both.sox > 0)]
ev = []
for t in cond.index:
    i = mu.index.get_loc(t)
    ev.append({"date": str(t.date()), "mu": r2(both.loc[t, "mu"]), "sox": r2(both.loc[t, "sox"]),
               "f20": r2(fwd(mu, i, 20)), "f20_vs_sox": r2(fwd(mu, i, 20) - fwd(sox, sox.index.get_loc(t), 20))})
evdf = pd.DataFrame(ev)
evdf_hist = evdf[evdf.date < str(ASOF.date())]
mem = ["MU", "SNDK", "WDC", "STX"]
comp = ["NVDA", "AMD", "AVGO", "ARM"]
res["mu"] = {
    "today": r2(today_mu), "sigma": r2(today_mu / sig), "close": r2(mu.iloc[-1]),
    "peak_2026": r2(peak), "peak_date": str(peak_d.date()), "from_peak": r2((mu.iloc[-1] / peak - 1) * 100),
    "events": rows,
    "neg_next_f20": stats(neg.f20_from_next), "pos_next_f20": stats(pos.f20_from_next),
    "neg_next_f60": stats(neg.f60_from_next),
    "mem_today": {t: r2((c[t].iloc[-1] / c[t].iloc[-2] - 1) * 100) for t in mem},
    "comp_today": {t: r2((c[t].iloc[-1] / c[t].iloc[-2] - 1) * 100) for t in comp},
    "sox_today": r2(sr.loc[ASOF]),
    "mu_down5_sox_up": {"n_hist": int(len(evdf_hist)), "f20": stats(evdf_hist.f20),
                        "f20_vs_sox": stats(evdf_hist.f20_vs_sox),
                        "recent": evdf.tail(6).to_dict("records")},
    "since_1208": {t: r2((c[t].iloc[-1] / c[t]["2026-12-08"] - 1) * 100) for t in mem + comp + ["^SOX"]},
}

# ---------- 2. ナスダック100入れ替え: 採用のアンソロピック、除外のコアウィーブ ----------
ant = c["ANT"].dropna()
antv = v["ANT"].dropna()
crwv = c["CRWV"].dropna()
crwvv = v["CRWV"].dropna()
ar = ant.pct_change() * 100
res["ndx"] = {
    "ant_first": str(ant.index[0].date()), "ant_n_days": int(len(ant)),
    "ant_today": r2(ar.iloc[-1]), "ant_close": r2(ant.iloc[-1]),
    "ant_sigma_all": r2(ar.iloc[-1] / ar.iloc[1:-1].std()),
    "ant_from_1214": r2((ant.iloc[-1] / ant["2026-12-14"] - 1) * 100),
    "ant_from_1202": r2((ant.iloc[-1] / ant["2026-12-02"] - 1) * 100) if pd.Timestamp("2026-12-02") in ant.index else None,
    "ant_vol_today_m": r2(antv.iloc[-1] / 1e6), "ant_vol_10d_m": r2(antv.iloc[-11:-1].mean() / 1e6),
    "ant_vol_ratio": r2(antv.iloc[-1] / antv.iloc[-11:-1].mean()),
    "ant_vol_vs_unlock": r2(antv.iloc[-1] / 303e6),
    "ant_rank_day": int((ar.dropna() >= ar.iloc[-1]).sum()),
    "crwv_today": r2((crwv.iloc[-1] / crwv.iloc[-2] - 1) * 100),
    "crwv_from_1211": r2((crwv.iloc[-1] / crwv["2026-12-11"] - 1) * 100),
    "crwv_from_1215": r2((crwv.iloc[-1] / crwv["2026-12-15"] - 1) * 100),
    "crwv_vol_ratio": r2(crwvv.iloc[-1] / crwvv.iloc[-11:-1].mean()),
    "qqq_vol_ratio": r2(vu["QQQ"].iloc[-1] / vu["QQQ"].iloc[-21:-1].mean()),
    "spy_vol_ratio": r2(vu["SPY"].iloc[-1] / vu["SPY"].iloc[-21:-1].mean()),
    "ndx_today": r2((c["^NDX"].iloc[-1] / c["^NDX"].iloc[-2] - 1) * 100),
}
# 過去の12月の満期日(第3金曜)の QQQ 出来高倍率
qv = v["QQQ"].dropna()
dec_wit = []
for y in range(2010, 2026):
    days = pd.date_range(f"{y}-12-01", f"{y}-12-31", freq="W-FRI")
    t = days[2]
    if t in qv.index:
        i = qv.index.get_loc(t)
        dec_wit.append(r2(qv.iloc[i] / qv.iloc[i - 20:i].mean()))
res["ndx"]["qqq_dec_witching_vol_ratio_hist"] = stats(dec_wit)

# ---------- 3. サイバーセキュリティ ----------
cb = c["CIBR"].dropna()
cbr = cb.pct_change() * 100
igv = c["IGV"].dropna()
cb21 = (cb / cb.shift(21) - 1) * 100
ath = cb.cummax()
# 最高値更新 かつ 21日 +15%以上 の日 (重複は20日空ける)
evs = []
last = None
for t in cb.index:
    if t >= ASOF:
        break
    if cb[t] >= ath[t] and cb21[t] >= 15:
        if last is None or (cb.index.get_loc(t) - cb.index.get_loc(last)) > 20:
            i = cb.index.get_loc(t)
            evs.append({"date": str(t.date()), "r21": r2(cb21[t]), "f20": r2(fwd(cb, i, 20)), "f60": r2(fwd(cb, i, 60))})
            last = t
allf20 = [(cb.iloc[i + 20] / cb.iloc[i] - 1) * 100 for i in range(len(cb) - 20)]
big4 = cbr[cbr >= 4].dropna()
res["cyber"] = {
    "cibr_today": r2(cbr.iloc[-1]), "cibr_sigma": r2(cbr.iloc[-1] / cbr.iloc[-251:-1].std()),
    "cibr_21d": r2(cb21.iloc[-1]), "cibr_ytd": r2((cb.iloc[-1] / cb[:"2025-12-31"].iloc[-1] - 1) * 100),
    "igv_21d": r2((cu["IGV"].iloc[-1] / cu["IGV"].iloc[-22] - 1) * 100), "igv_ytd": r2((igv.iloc[-1] / igv[:"2025-12-31"].iloc[-1] - 1) * 100),
    "igv_from_high": r2((igv.iloc[-1] / igv.max() - 1) * 100), "igv_high_date": str(igv.idxmax().date()),
    "cibr_ath": bool(cb.iloc[-1] >= cb.max()),
    "panw_21d": r2((cu["PANW"].iloc[-1] / cu["PANW"].iloc[-22] - 1) * 100),
    "crwd_21d": r2((cu["CRWD"].iloc[-1] / cu["CRWD"].iloc[-22] - 1) * 100),
    "net_21d": r2((cu["NET"].iloc[-1] / cu["NET"].iloc[-22] - 1) * 100),
    "today": {t: r2((c[t].iloc[-1] / c[t].iloc[-2] - 1) * 100) for t in ["CRWD", "PANW", "NET", "IGV", "CIBR"]},
    "n_days_4pct": int(len(big4)), "first_date": str(cb.index[0].date()),
    "ath_momo_events": evs, "ath_momo_f20": stats([e["f20"] for e in evs]), "ath_momo_f60": stats([e["f60"] for e in evs]),
    "all_f20": stats(allf20),
    "cibr_vs_spy_63d": r2(((cb.iloc[-1] / cb.iloc[-64]) / (cu["SPY"].iloc[-1] / cu["SPY"].iloc[-64]) - 1) * 100),
}

# ---------- 4. VIX 3日で -31% ----------
vix = c["^VIX"].dropna()
spx = c["^GSPC"].dropna()
v3 = (vix / vix.shift(3) - 1) * 100
cond = (v3 <= -30) & (vix.shift(3) >= 20)
evs = []
last = None
for t in vix.index[cond]:
    if t >= ASOF:
        continue
    if last is not None and (vix.index.get_loc(t) - vix.index.get_loc(last)) <= 10:
        continue
    i = spx.index.get_loc(t)
    lo60 = spx.iloc[i + 1:i + 61].min() if i + 60 < len(spx) else np.nan
    prior_low = spx.iloc[max(0, i - 20):i].min()
    evs.append({"date": str(t.date()), "vix_from": r2(vix.shift(3)[t]), "vix": r2(vix[t]), "chg3": r2(v3[t]),
                "f5": r2(fwd(spx, i, 5)), "f20": r2(fwd(spx, i, 20)), "f60": r2(fwd(spx, i, 60)),
                "retest": None if np.isnan(lo60) else bool(lo60 < prior_low)})
    last = t
evdf = pd.DataFrame(evs)
allspx20 = [(spx.iloc[i + 20] / spx.iloc[i] - 1) * 100 for i in range(len(spx) - 20)]
res["vix"] = {
    "now": r2(vix.iloc[-1]), "from": r2(vix.iloc[-4]), "chg3": r2(v3.iloc[-1]),
    "vix9d": r2(c["^VIX9D"].iloc[-1]), "term": r2(vix.iloc[-1] / c["^VIX3M"].iloc[-1]),
    "events_n": int(len(evdf)), "f5": stats(evdf.f5), "f20": stats(evdf.f20), "f60": stats(evdf.f60),
    "retest_n": int(evdf.retest.dropna().sum()), "retest_base": int(evdf.retest.dropna().shape[0]),
    "events_recent": evdf.tail(8).to_dict("records"), "all_f20": stats(allspx20),
    "first_year": str(vix.index[0].year),
    "spx_3d": r2((spx.iloc[-1] / spx.iloc[-4] - 1) * 100),
    "nov23_check": {"vix_1120": r2(vix["2026-11-20"]), "vix_1124": r2(vix["2026-11-24"]) if pd.Timestamp("2026-11-24") in vix.index else None},
}

# ---------- 5. 3日続伸の中身: 幅は広がったか、守りの銘柄も上がったか ----------
base = pd.Timestamp("2026-12-15")
tick = ["SPY", "RSP", "QQQ", "IWM", "XLK", "XLC", "XLY", "XLF", "XLI", "XLE", "XLB", "XLP", "XLU", "XLV", "XLRE", "KRE", "^SOX"]
r3 = {t: r2((c[t].iloc[-1] / c[t][base] - 1) * 100) for t in tick}
r1 = {t: r2((c[t].iloc[-1] / c[t].iloc[-2] - 1) * 100) for t in tick}
spy = c["SPY"].dropna()
rsp = c["RSP"].dropna()
sr_ = spy.pct_change() * 100
rr_ = rsp.pct_change() * 100
# 3日累計で SPY +5%以上 の局面で RSP/SPY 比率
s3 = (spy / spy.shift(3) - 1) * 100
q3 = (rsp / rsp.shift(3) - 1) * 100
cond = (s3 >= 5) & q3.reindex(s3.index).notna()
evs = []
last = None
for t in s3.index[cond]:
    if t >= ASOF:
        continue
    if last is not None and (s3.index.get_loc(t) - s3.index.get_loc(last)) <= 10:
        continue
    i = spy.index.get_loc(t)
    evs.append({"date": str(t.date()), "spy3": r2(s3[t]), "ratio": r2(q3.reindex(s3.index)[t] / s3[t]), "f20": r2(fwd(spy, i, 20))})
    last = t
edf5 = pd.DataFrame(evs)
edf5 = edf5[edf5.date >= "2003-06-01"]
defs = ["XLP", "XLU", "XLV"]
res["breadth"] = {
    "r3": r3, "r1": r1, "ratio_today": r2(rr_.iloc[-1] / sr_.iloc[-1]), "ratio_3d": r2(q3.iloc[-1] / s3.iloc[-1]),
    "spy_3d": r2(s3.iloc[-1]), "rsp_3d": r2(q3.iloc[-1]),
    "def_avg_3d": r2(np.mean([r3[t] for t in defs])), "xlk_minus_def_3d": r2(r3["XLK"] - np.mean([r3[t] for t in defs])),
    "spy5_events": int(len(edf5)), "spy5_ratio": stats(edf5.ratio), "spy5_f20": stats(edf5.f20),
    "spy5_low_ratio": edf5.sort_values("ratio").head(5).to_dict("records"),
    "rsp_from_1006": r2((rsp.iloc[-1] / rsp["2026-10-06"] - 1) * 100), "spy_from_1006": r2((spy.iloc[-1] / spy["2026-10-06"] - 1) * 100),
}

# ---------- snapshot ----------
def chg(t):
    s = c[t].dropna()
    return r2(s.iloc[-1]), r2((s.iloc[-1] / s.iloc[-2] - 1) * 100)


def bp(t):
    s = c[t].dropna()
    return r2(s.iloc[-1]), r2((s.iloc[-1] - s.iloc[-2]) * 100)


snap = {t: chg(t) for t in ["^GSPC", "^DJI", "^NDX", "^RUT", "^SOX", "RSP", "NVDA", "MU", "ANT", "^VIX", "JPY=X", "DX-Y.NYB",
                             "CL=F", "BZ=F", "GC=F", "BTC-USD", "NKD=F", "CIBR"]}
snap["^TNX"] = bp("^TNX")
snap["^TYX"] = bp("^TYX")
snap["^IRX"] = bp("^IRX")
snap["SHY"] = chg("SHY")
snap["spx_wk"] = r2((spx.iloc[-1] / spx["2026-12-11"] - 1) * 100)
snap["ndx_wk"] = r2((c["^NDX"].iloc[-1] / c["^NDX"]["2026-12-11"] - 1) * 100)
snap["spx_mtd"] = r2((spx.iloc[-1] / spx["2026-11-30"] - 1) * 100)
snap["spx_ytd"] = r2((spx.iloc[-1] / spx[:"2025-12-31"].iloc[-1] - 1) * 100)
snap["spx_from_high"] = r2((spx.iloc[-1] / spx[spx.index >= "2025-01-01"].max() - 1) * 100)
res["snapshot"] = snap

json.dump(res, open("insights/data/analysis/2026-12-19.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
