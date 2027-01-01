"""分析の視点 2027-01-02(週末版)。米国は2026-12-31まで、1/1は休場。"""
import json, numpy as np, pandas as pd
D = "/tmp/market-data/"
d = pd.read_parquet(D + "daily.parquet")
p = d.pivot(index="date", columns="ticker", values="close").sort_index()
f = pd.read_parquet(D + "fred.parquet").pivot(index="date", columns="series", values="value").sort_index()
fu = json.load(open(D + "fundamentals.json"))
out = {}
r2 = lambda x: None if pd.isna(x) else round(float(x), 2)

# 1. 最初の5営業日 → 年間
spx = p["^GSPC"].dropna()
rows = []
for y in range(2001, 2027):
    prev = spx[spx.index.year == y - 1].iloc[-1]
    cur = spx[spx.index.year == y]
    f5 = cur.iloc[4] / prev - 1
    jan = cur[cur.index.month == 1].iloc[-1] / prev - 1
    yr = cur.iloc[-1] / prev - 1
    rest = cur.iloc[-1] / cur.iloc[4] - 1
    rows.append(dict(year=y, first5=f5 * 100, jan=jan * 100, year_ret=yr * 100, rest=rest * 100))
t = pd.DataFrame(rows)
up5 = t[t.first5 > 0]; dn5 = t[t.first5 <= 0]
out["first5"] = dict(
    n=len(t), up5_n=len(up5), up5_year_up=int((up5.year_ret > 0).sum()), up5_year_med=r2(up5.year_ret.median()),
    dn5_n=len(dn5), dn5_year_up=int((dn5.year_ret > 0).sum()), dn5_year_med=r2(dn5.year_ret.median()),
    all_year_up=int((t.year_ret > 0).sum()),
    hit=int(((t.first5 > 0) == (t.year_ret > 0)).sum()),
    corr_first5_rest=r2(t.first5.corr(t.rest)),
    dn5_rest_up=int((dn5.rest > 0).sum()), up5_rest_up=int((up5.rest > 0).sum()),
    table=t.round(2).to_dict("records"))
# 条件: 前年末が200日線の下
ma200 = spx.rolling(200).mean()
below = []
for y in range(2001, 2027):
    e = spx[spx.index.year == y - 1].index[-1]
    if spx[e] < ma200[e]:
        below.append(y)
out["first5"]["below200_years"] = [dict(year=y, **{k: r2(v) for k, v in t.set_index("year").loc[y, ["first5", "year_ret"]].items()}) for y in below]
e26 = spx.index[-1]
out["first5"]["spx_end2026"] = r2(spx[e26]); out["first5"]["ma200_end2026"] = r2(ma200[e26])
# 日経の大発会週(最初の5営業日)と米国の最初の5日の関係
nk = p["^N225"].dropna()
nkrows = []
for y in range(2001, 2026 + 1):
    pn = nk[nk.index.year == y - 1]; cn = nk[nk.index.year == y]
    if len(cn) < 5: continue
    nkrows.append(dict(year=y, nk5=(cn.iloc[4] / pn.iloc[-1] - 1) * 100))
nkd = pd.DataFrame(nkrows).merge(t, on="year")
out["first5"]["corr_us5_nk5"] = r2(nkd.first5.corr(nkd.nk5))
out["first5"]["nk5_same_sign"] = int((np.sign(nkd.first5) == np.sign(nkd.nk5)).sum()); out["first5"]["nk_n"] = len(nkd)

# 2. 雇用統計の日(第1金曜で近似)、利上げ局面と他
dgs2 = f["DGS2"].dropna()
px = p[["SPY", "JPY=X", "^TNX"]].copy()
dates = spx.index[spx.index >= "2003-01-01"]
fri = [dt for dt in dates if dt.weekday() == 4 and dt.day <= 7]
hike = [("2004-06-30", "2006-06-29"), ("2015-12-16", "2018-12-19"), ("2022-03-16", "2023-07-26"), ("2026-09-16", "2026-12-31")]
def in_hike(dt): return any(pd.Timestamp(a) <= dt <= pd.Timestamp(b) for a, b in hike)
rec = []
for dt in fri:
    i = spx.index.get_loc(dt)
    if i == 0: continue
    pv = spx.index[i - 1]
    s = (spx[dt] / spx[pv] - 1) * 100
    y2 = (dgs2.get(dt, np.nan) - dgs2.get(pv, np.nan)) * 100
    jp = (p["JPY=X"].get(dt, np.nan) / p["JPY=X"].get(pv, np.nan) - 1) * 100
    rec.append(dict(date=dt, spx=s, d2y=y2, usdjpy=jp, hike=in_hike(dt)))
nf = pd.DataFrame(rec).dropna()
allr = spx.pct_change().mul(100)
allr = allr[allr.index >= "2003-01-01"]
res = {}
for k, g in [("hike", nf[nf.hike]), ("other", nf[~nf.hike])]:
    res[k] = dict(n=len(g), abs_spx=r2(g.spx.abs().mean()), abs_2y=r2(g.d2y.abs().mean()),
                  corr_spx_2y=r2(g.spx.corr(g.d2y)), corr_jpy_2y=r2(g.usdjpy.corr(g.d2y)),
                  big_2y_up_spx_med=r2(g[g.d2y >= 8].spx.median()), big_2y_up_n=int((g.d2y >= 8).sum()),
                  big_2y_dn_spx_med=r2(g[g.d2y <= -8].spx.median()), big_2y_dn_n=int((g.d2y <= -8).sum()),
                  jpy_per_10bp=r2(np.polyfit(g.d2y, g.usdjpy, 1)[0] * 10))
res["all_days_abs_spx"] = r2(allr.abs().mean())
# 2026年の雇用統計の日
res["y2026"] = nf[nf.date >= "2026-01-01"].assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d")).round(2).to_dict("records")
res["payems_last"] = {str(k.date()): r2(v) for k, v in f["PAYEMS"].dropna().diff().tail(4).items()}
res["unrate_last"] = {str(k.date()): r2(v) for k, v in f["UNRATE"].dropna().tail(3).items()}
out["nfp"] = res

# 3. ブレント−WTI
x = p[["BZ=F", "CL=F"]].dropna(); sp = x["BZ=F"] - x["CL=F"]; sp20 = sp.rolling(20).mean()
base = sp20["2015":"2025"].dropna()
out["brent_wti"] = dict(last=r2(sp.iloc[-1]), last_date=str(sp.index[-1].date()), avg20=r2(sp20.iloc[-1]),
    pct_since2015=r2((base < sp20.iloc[-1]).mean() * 100),
    mean_2015_2025=r2(sp["2015":"2025"].mean()), mean_2026=r2(sp["2026"].mean()),
    max_2026=r2(sp["2026"].max()), max_2026_date=str(sp["2026"].idxmax().date()),
    dec31=dict(brent=r2((x["BZ=F"].iloc[-1] / x["BZ=F"].iloc[-2] - 1) * 100), wti=r2((x["CL=F"].iloc[-1] / x["CL=F"].iloc[-2] - 1) * 100),
               brent_px=r2(x["BZ=F"].iloc[-1]), wti_px=r2(x["CL=F"].iloc[-1])),
    monthly_avg=sp.resample("ME").mean()["2026"].round(2).tolist())
# 原油と日本株: 2026年のWTIとブレントの日次変化に対する日経、ドル円の相関
r = p[["BZ=F", "CL=F", "^N225", "JPY=X", "XLE"]].pct_change(fill_method=None).loc["2026"]
out["brent_wti"]["corr2026"] = {k: r2(r["BZ=F"].corr(r[k])) for k in ["^N225", "JPY=X", "XLE"]}
# スプレッド上位10%の日(20日平均)のあと20日のブレントの変化
fwd = x["BZ=F"].shift(-20) / x["BZ=F"] - 1
thr = base.quantile(0.9)
hi = sp20["2015":"2025"] > thr
out["brent_wti"]["p90"] = r2(thr)
out["brent_wti"]["fwd20_brent_hi"] = r2(fwd["2015":"2025"][hi].median() * 100)
out["brent_wti"]["fwd20_brent_all"] = r2(fwd["2015":"2025"].median() * 100)
out["brent_wti"]["fwd20_sp_change_hi"] = r2((sp20.shift(-20) - sp20)["2015":"2025"][hi].median())

# 4. バリュエーション: 予想PER(取得時点)と10年・実質金利
tnx = p["^TNX"].dropna(); dfii = f["DFII10"].dropna()
big = {k: dict(fpe=r2(v.get("forwardPE")), tpe=r2(v.get("trailingPE"))) for k, v in fu.items() if k in ["MSFT","GOOGL","AMZN","META","NVDA","AVGO","ORCL","MU","TSM"]}
out["val"] = dict(tnx=r2(tnx.iloc[-1]), tnx_date=str(tnx.index[-1].date()), dfii=r2(dfii.iloc[-1]), dfii_date=str(dfii.index[-1].date()),
    dfii_max_since2003=r2(dfii["2003":].max()), dfii_max_date=str(dfii["2003":].idxmax().date()),
    dfii_pct_since2003=r2((dfii["2003":] < dfii.iloc[-1]).mean() * 100),
    dfii_2008max=r2(dfii["2008"].max()), t10yie=r2(f["T10YIE"].dropna().iloc[-1]),
    ey_169=r2(100 / 16.9), gap_169=r2(100 / 16.9 - tnx.iloc[-1]), real_gap_169=r2(100 / 16.9 - dfii.iloc[-1]),
    fundamentals=big)
# 10年が1年で+100bp以上上がった年の翌年のS&P500
yrs = []
for y in range(2001, 2026):
    ty = tnx[tnx.index.year == y]; tp = tnx[tnx.index.year == y - 1]
    ch = (ty.iloc[-1] - tp.iloc[-1]) * 100
    if ch >= 100:
        nxt = t.set_index("year").loc[y + 1, "year_ret"] if y + 1 <= 2026 else np.nan
        yrs.append(dict(year=y, d10y_bp=r2(ch), next_spx=r2(nxt)))
out["val"]["tnx_up100_years"] = yrs
out["val"]["tnx_2026_bp"] = r2((tnx.iloc[-1] - tnx[tnx.index.year == 2025].iloc[-1]) * 100)

json.dump(out, open("/home/user/market-hp/insights/data/analysis/2027-01-02.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("table",)} for k, v in out.items()}, ensure_ascii=False, indent=1, default=str))
