"""分析の視点 2026-12-09 (12/8 NY引けまで)"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
d = pd.read_parquet(D + "daily.parquet")
p = d.pivot(index="date", columns="ticker", values="close").sort_index()
ASOF = pd.Timestamp("2026-12-08")
p = p[p.index <= ASOF]
r = p.pct_change(fill_method=None) * 100
out = {}

def fwd(s, idx, n=20):
    res = []
    for t in idx:
        i = s.index.get_loc(t)
        if i + n < len(s):
            res.append(s.iloc[i + n] / s.iloc[i] * 100 - 100)
    return res

def sep(idx, gap=10):
    keep = []
    for t in idx:
        if not keep or (t - keep[-1]).days > gap:
            keep.append(t)
    return keep

# ---------- A. ソフトウェア・サイバーの反発 vs 半導体 ----------
a = {}
for t in ["IGV", "CIBR", "PANW", "CRWD", "NET", "MSFT", "ORCL", "^SOX", "SMH", "MU", "SNDK", "WDC", "STX", "NVDA", "AMD", "^NDX", "^GSPC"]:
    a[t] = {"1d": round(r[t].iloc[-1], 2),
            "5d": round((p[t].iloc[-1] / p[t].iloc[-6] - 1) * 100, 2),
            "21d": round((p[t].iloc[-1] / p[t].iloc[-22] - 1) * 100, 2)}
spread = (r["IGV"] - r["^SOX"]).dropna()
a["igv_minus_sox_1d"] = round(spread.iloc[-1], 2)
a["igv_minus_sox_1d_pctile"] = round((spread < spread.iloc[-1]).mean() * 100, 1)
a["spread_sample_start"] = str(spread.index[0].date())
cond = spread[(spread >= 4.0) & (r["^SOX"].reindex(spread.index) < 0)]
ev = sep([t for t in cond.index if t < ASOF])
a["igv_beat_sox_4pt_sox_down_n"] = len(ev)
a["igv_beat_sox_events"] = [str(t.date()) for t in ev]
igv_rel = (p["IGV"] / p["SOXX"]).dropna()
fr = []
for t in ev:
    i = igv_rel.index.get_loc(t) if t in igv_rel.index else None
    if i is not None and i + 20 < len(igv_rel):
        fr.append(igv_rel.iloc[i + 20] / igv_rel.iloc[i] * 100 - 100)
a["after20_igv_vs_soxx_n"] = len(fr)
a["after20_igv_vs_soxx_up"] = int(sum(x > 0 for x in fr))
a["after20_igv_vs_soxx_median"] = round(float(np.median(fr)), 2) if fr else None
# IGVの1か月相対(SOXX比)
rr = igv_rel.pct_change(21) * 100
a["igv_vs_soxx_21d"] = round(rr.iloc[-1], 2)
a["igv_vs_soxx_21d_pctile"] = round((rr.dropna() < rr.iloc[-1]).mean() * 100, 1)
# IGVの高値からの下落
a["igv_dd_from_252d_high"] = round((p["IGV"].iloc[-1] / p["IGV"].iloc[-252:].max() - 1) * 100, 2)
a["cibr_dd_from_252d_high"] = round((p["CIBR"].iloc[-1] / p["CIBR"].iloc[-252:].max() - 1) * 100, 2)
c21 = p["CIBR"].pct_change(21) * 100
a["cibr_21d_pctile"] = round((c21.dropna() < c21.iloc[-1]).mean() * 100, 1)
a["cibr_since"] = str(p["CIBR"].dropna().index[0].date())
# CIBRの1か月+20%以上の後
ev2 = sep([t for t in c21[c21 >= 20].index if t < ASOF - pd.Timedelta(days=5)], 30)
f2 = fwd(p["CIBR"].dropna(), ev2, 20)
a["cibr_21d_20pct_events"] = [str(t.date()) for t in ev2]
a["cibr_after20"] = [round(x, 2) for x in f2]
out["A_software_vs_semis"] = a

# ---------- B. メモリのピーク論 ----------
b = {}
for t in ["MU", "SNDK", "WDC", "STX", "000660.KS", "005930.KS", "285A.T"]:
    s = p[t].dropna()
    hi = s.iloc[-252:].max(); hid = s.iloc[-252:].idxmax()
    b[t] = {"last": round(s.iloc[-1], 2), "last_date": str(s.index[-1].date()),
            "dd_from_1y_high": round((s.iloc[-1] / hi - 1) * 100, 2), "high_date": str(hid.date()),
            "21d": round((s.iloc[-1] / s.iloc[-22] - 1) * 100, 2),
            "252d": round((s.iloc[-1] / s.iloc[-253] - 1) * 100, 1) if len(s) > 253 else None}
mu = p["MU"].dropna()
b["mu_2d"] = round((mu.iloc[-1] / mu.iloc[-3] - 1) * 100, 2)
# MUの1年高値から-35%以上: 過去の局面とその後60日
ddmu = mu / mu.rolling(252, min_periods=200).max() - 1
evm = sep([t for t in ddmu[ddmu <= -0.35].index if t < ASOF - pd.Timedelta(days=5)], 120)
b["mu_dd35_events"] = [str(t.date()) for t in evm]
b["mu_dd35_after60"] = [round(x, 1) for x in fwd(mu, evm, 60)]
b["mu_dd_now"] = round(ddmu.iloc[-1] * 100, 2)
# 米メモリと韓国メモリの相関(60日)
k = r[["MU", "000660.KS"]].dropna()
b["mu_vs_hynix_sameday_corr60"] = round(k.tail(60).corr().iloc[0, 1], 2)
# 韓国は米国の翌日に反応するので、MU(t) と ハイニックス(t+1)
kk = pd.concat([r["MU"], r["000660.KS"].shift(-1)], axis=1).dropna().tail(60)
b["mu_vs_hynix_nextday_corr60"] = round(kk.corr().iloc[0, 1], 2)
# MUの決算前後(12/17): MU 1d move distribution, last 250d sd
b["mu_sd250"] = round(r["MU"].tail(250).std(), 2)
out["B_memory_peak"] = b

# ---------- C. ドル円160円とFOMC ----------
c = {}
jp = p["JPY=X"].dropna()
c["last"] = round(jp.iloc[-1], 3)
c["days_ge_160_since2000"] = int((jp >= 160).sum())
first = jp[jp >= 160].index
c["first_ge_160"] = str(first[0].date()) if len(first) else None
c["ge_160_by_year"] = {str(y): int(v) for y, v in (jp[jp >= 160]).groupby(jp[jp >= 160].index.year).size().items()}
c["max_since2000"] = round(jp.max(), 3); c["max_date"] = str(jp.idxmax().date())
# 2026年7月末前後
w = jp["2026-07-24":"2026-08-10"]
c["jul_aug_2026"] = {str(k.date()): round(v, 3) for k, v in w.items()}
jr = jp.pct_change() * 100
c["biggest_down_days_2024_2026"] = {str(k.date()): round(v, 2) for k, v in jr["2024":].nsmallest(6).items()}
# 金利差との連動(60日): ドル円 vs 米2年(FVXで代用せず IRX/FVX/TNX)
for t in ["^IRX", "^FVX", "^TNX"]:
    # JPY=X の日足は日付が米国の取引日より1日後ろにずれる(同日相関≈0、翌日の足との相関で確認)ため1日ずらす
    x = pd.concat([jr.shift(-1), p[t].diff()], axis=1, sort=True).dropna().tail(60)
    c[f"corr60_usdjpy_vs_{t}"] = round(x.corr().iloc[0, 1], 2)
    x2 = pd.concat([jr.shift(-1), p[t].diff()], axis=1, sort=True).dropna().loc["2025-01-01":"2025-12-31"]
    c[f"corr2025_usdjpy_vs_{t}"] = round(x2.corr().iloc[0, 1], 2)
c["usdjpy_21d"] = round((jp.iloc[-1] / jp.iloc[-22] - 1) * 100, 2)
c["usdjpy_sd250"] = round(jr.tail(250).std(), 3)
c["dxy_21d"] = round((p["DX-Y.NYB"].iloc[-1] / p["DX-Y.NYB"].iloc[-22] - 1) * 100, 2)
# 円の相対: ドル指数に対する円の弱さ(ユーロ円代用はないのでドル円/ドル指数)
c["usdjpy_minus_dxy_21d"] = round(c["usdjpy_21d"] - c["dxy_21d"], 2)
out["C_usdjpy_160"] = c

# ---------- D. 利回り曲線(2年-10年) ----------
dd = {}
f = pd.read_parquet(D + "fred.parquet")
fp = f.pivot(index="date", columns="series", values="value").sort_index()
if "T10Y2Y" in fp:
    s = fp["T10Y2Y"].dropna() * 100
    dd["fred_2s10s_last"] = round(s.iloc[-1], 1); dd["fred_last_date"] = str(s.index[-1].date())
    lower = s[s <= s.iloc[-1]]
    prev = lower[lower.index < s.index[-1]]
    dd["fred_2s10s_last_time_this_low"] = str(prev.index[-1].date()) if len(prev) else None
    dd["fred_2s10s_21d_chg"] = round(s.iloc[-1] - s.iloc[-22], 1)
    dd["fred_2s_last"] = float(fp["DGS2"].dropna().iloc[-1]); dd["fred_2s_date"] = str(fp["DGS2"].dropna().index[-1].date())
    # 利上げ局面で2s10sが縮小した後の株
    s3 = fp["T10Y3M"].dropna() * 100
    dd["fred_3m10y_last"] = round(s3.iloc[-1], 1)
y = (p["^TNX"] - p["^IRX"]).dropna() * 100
dd["yahoo_3m10y_last"] = round(y.iloc[-1], 1)
prev = y[(y <= y.iloc[-1]) & (y.index < y.index[-1])]
dd["yahoo_3m10y_last_time_this_low"] = str(prev.index[-1].date()) if len(prev) else None
dd["yahoo_3m10y_21d_chg"] = round(y.iloc[-1] - y.iloc[-22], 1)
z = (p["^TNX"] - p["^FVX"]).dropna() * 100
dd["yahoo_5s10s_last"] = round(z.iloc[-1], 1)
prev = z[(z <= z.iloc[-1]) & (z.index < z.index[-1])]
dd["yahoo_5s10s_last_time_this_low"] = str(prev.index[-1].date()) if len(prev) else None
dd["tnx_last_two"] = [round(v, 3) for v in p["^TNX"].iloc[-2:]]
out["D_curve"] = dd

json.dump(out, open("/home/user/market-hp/insights/data/analysis/2026-12-09.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
