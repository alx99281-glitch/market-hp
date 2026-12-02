"""分析の視点 2026-12-03 号(対象: 2026-12-02 の米国市場)の検証スクリプト。

データ: /tmp/market-data/daily.parquet(GitHub Actions 取得)。
出力: insights/data/analysis/2026-12-03.json
"""
import json
import numpy as np
import pandas as pd

ASOF = pd.Timestamp("2026-12-02")
d = pd.read_parquet("/tmp/market-data/daily.parquet")
d["date"] = pd.to_datetime(d["date"])
d = d[d["date"] <= ASOF]
px = d.pivot(index="date", columns="ticker", values="close").sort_index()
out = {}


def r(t):
    return px[t].dropna().pct_change()


def fwd(t, n):
    s = px[t].dropna()
    return s.shift(-n) / s - 1


def last(t):
    s = px[t].dropna()
    return {"date": str(s.index[-1].date()), "close": round(float(s.iloc[-1]), 4),
            "chg_pct": round(float(s.pct_change().iloc[-1] * 100), 2)}


snap = {t: last(t) for t in ["^GSPC", "^DJI", "^NDX", "^SOX", "^RUT", "RSP", "NVDA", "AMD", "MU", "MRVL",
                             "AVGO", "TSM", "SNDK", "XLV", "XLK", "XLF", "XLP", "XLE", "XLI", "XLU",
                             "^TNX", "^IRX", "^FVX", "^TYX", "^VIX", "JPY=X", "CL=F", "BZ=F", "GC=F",
                             "BTC-USD", "SMH", "SOXX", "IGV", "ORCL", "META", "MSFT", "GOOGL", "AMZN",
                             "AAPL", "SHY", "TLT", "HYG", "DX-Y.NYB", "^VIX9D", "^VIX3M"] if t in px}
out["snapshot"] = snap

# ---- 1. ダウ上昇・ナスダック100下落の乖離、ダウの連騰 ----
dji, ndx, spx = r("^DJI"), r("^NDX"), r("^GSPC")
df = pd.concat({"dji": dji, "ndx": ndx, "spx": spx}, axis=1).dropna()
df = df[df.index >= "2000-01-01"]
cond = (df.dji >= 0.005) & (df.ndx <= -0.004)
ev = df[cond]
f20n = fwd("^NDX", 20).reindex(ev.index)
f20d = fwd("^DJI", 20).reindex(ev.index)
f20s = fwd("^GSPC", 20).reindex(ev.index)
f5n = fwd("^NDX", 5).reindex(ev.index)
hist = ev.index[ev.index < ASOF]
allf20n = fwd("^NDX", 20).dropna()
allf20n = allf20n[allf20n.index >= "2000-01-01"]
by_year = ev.groupby(ev.index.year).size()
# ダウの連騰
up = (dji > 0).astype(int)
streak = up.groupby((up != up.shift()).cumsum()).cumsum() * up
cur_streak = int(streak.iloc[-1])
# 同じ長さ以上の連騰の開始(初回到達)日
hits = streak[(streak == cur_streak)]
hits = hits[hits.index >= "2000-01-01"]
# ダウ連騰中のナスダック100の累計
st_start = streak.index[-cur_streak]
st_base = streak.index[-cur_streak - 1]
ndx_during = float(px["^NDX"].loc[ASOF] / px["^NDX"].loc[st_base] - 1)
dji_during = float(px["^DJI"].loc[ASOF] / px["^DJI"].loc[st_base] - 1)
spx_during = float(px["^GSPC"].loc[ASOF] / px["^GSPC"].loc[st_base] - 1)
sox_during = float(px["^SOX"].loc[ASOF] / px["^SOX"].loc[st_base] - 1)
# 20日の相対(ダウ÷NDX)の分位
rel20 = (px["^DJI"] / px["^NDX"]).pct_change(20)
rel20 = rel20[rel20.index >= "2000-01-01"].dropna()
out["dow_ndx"] = {
    "n_events_ex_today": int(len(hist)),
    "today_in_events": bool(ASOF in ev.index),
    "events_since_2025": int((hist >= "2025-01-01").sum()),
    "events_2026": int((hist >= "2026-01-01").sum()),
    "by_year_recent": {int(k): int(v) for k, v in by_year.items() if k >= 2018},
    "fwd20_ndx_up_n": int((f20n.loc[hist].dropna() > 0).sum()),
    "fwd20_ndx_n": int(f20n.loc[hist].dropna().size),
    "fwd20_ndx_median_pct": round(float(f20n.loc[hist].dropna().median() * 100), 2),
    "fwd20_dji_median_pct": round(float(f20d.loc[hist].dropna().median() * 100), 2),
    "fwd20_dji_minus_ndx_median_pct": round(float((f20d - f20n).loc[hist].dropna().median() * 100), 2),
    "fwd20_dji_beats_ndx_n": int(((f20d - f20n).loc[hist].dropna() > 0).sum()),
    "fwd5_ndx_up_n": int((f5n.loc[hist].dropna() > 0).sum()),
    "all_fwd20_ndx_up_pct": round(float((allf20n > 0).mean() * 100), 1),
    "all_fwd20_ndx_median_pct": round(float(allf20n.median() * 100), 2),
    "dow_streak": cur_streak,
    "dow_streak_since": str(st_start.date()),
    "dow_streak_cum_pct": round(dji_during * 100, 2) if dji_during is not None else None,
    "ndx_same_period_pct": round(ndx_during * 100, 2),
    "spx_same_period_pct": round(spx_during * 100, 2),
    "sox_same_period_pct": round(sox_during * 100, 2),
    "prior_streak_same_len_dates": [str(x.date()) for x in hits.index if x < ASOF][-6:],
    "dji_vs_ndx_20d_rel_pct": round(float(rel20.iloc[-1] * 100), 2),
    "dji_vs_ndx_20d_rel_pctile": round(float((rel20 <= rel20.iloc[-1]).mean() * 100), 1),
    "last_events": [str(x.date()) for x in hist[-8:]],
}

# ---- 2. エヌビディアの出遅れ: SOX・AMD との差、11/12 以降 ----
def cum(t, a, b=ASOF):
    s = px[t].dropna()
    s0 = s.loc[:a].iloc[-1]
    return float(s.loc[:b].iloc[-1] / s0 - 1)

base = pd.Timestamp("2026-11-11")  # CEO辞任報道(11/12)の前日
nv = {}
for t in ["NVDA", "AMD", "AVGO", "MU", "TSM", "^SOX", "SMH", "MRVL", "^NDX"]:
    if t in px:
        nv[t] = round(cum(t, base) * 100, 2)
# 60日ベータと残差
rn, rs = r("NVDA"), r("^SOX")
x = pd.concat({"n": rn, "s": rs}, axis=1).dropna()
w = x.iloc[-61:-1]
beta = float(np.cov(w.n, w.s)[0, 1] / w.s.var())
resid_today = float(x.n.iloc[-1] - beta * x.s.iloc[-1])
# 11/12 以降の残差の累計
xx = x[x.index > base]
w2 = x[(x.index <= base)].iloc[-120:]
beta_pre = float(np.cov(w2.n, w2.s)[0, 1] / w2.s.var())
resid_cum = float(((xx.n - beta_pre * xx.s)).sum())
# NVDA÷SOX の相対の水準(20日変化)の分位
relns = (px["NVDA"] / px["^SOX"]).dropna()
rel20n = relns.pct_change(20).dropna()
relsince = relns / relns.loc[:base].iloc[-1] - 1
# SOX が上がった日に NVDA が下げた日数(11/12以降)
both = x[x.index > base]
out["nvda"] = {
    "since_2026_11_11_pct": nv,
    "beta60_vs_sox": round(beta, 2),
    "beta120_pre_vs_sox": round(beta_pre, 2),
    "resid_today_pct": round(resid_today * 100, 2),
    "resid_cum_since_pct": round(resid_cum * 100, 2),
    "days_since": int(len(both)),
    "days_sox_up_nvda_down": int(((both.s > 0) & (both.n < 0)).sum()),
    "days_nvda_beats_sox": int((both.n > both.s).sum()),
    "rel20_pct": round(float(rel20n.iloc[-1] * 100), 2),
    "rel20_pctile_since_2000": round(float((rel20n <= rel20n.iloc[-1]).mean() * 100), 1),
    "nvda_from_52w_high_pct": round(float(px["NVDA"].iloc[-1] / px["NVDA"].iloc[-252:].max() - 1) * 100, 2),
}

# ---- 3. マーベル: 決算翌日の反応(見通し上振れでも下げ) ----
mr = r("MRVL")
mx = pd.concat({"m": mr, "s": r("^SOX")}, axis=1, sort=True).dropna()
out["mrvl"] = {
    "today_pct": round(float(mx.m.iloc[-1] * 100), 2),
    "sox_today_pct": round(float(mx.s.iloc[-1] * 100), 2),
    "excess_today_pct": round(float((mx.m - mx.s).iloc[-1] * 100), 2),
    "vol250_pct": round(float(mx.m.iloc[-251:-1].std() * 100), 2),
    "sigma": round(float(mx.m.iloc[-1] / mx.m.iloc[-251:-1].std()), 2),
    "since_2026_10_28_pct": round(cum("MRVL", pd.Timestamp("2026-10-28")) * 100, 2),
    "sox_since_2026_10_28_pct": round(cum("^SOX", pd.Timestamp("2026-10-28")) * 100, 2),
    "from_52w_high_pct": round(float(px["MRVL"].iloc[-1] / px["MRVL"].iloc[-252:].max() - 1) * 100, 2),
    "data_start": str(px["MRVL"].dropna().index[0].date()),
}
# 過去の決算翌日に近い大きな超過下落(SOX比 -5%以下)の後
big = (mx.m - mx.s)
bigdays = big[(big <= -0.05) & (big.index < ASOF)]
f20m = fwd("MRVL", 20).reindex(bigdays.index).dropna()
out["mrvl"]["excess_le_-5_n"] = int(len(bigdays))
out["mrvl"]["excess_le_-5_fwd20_up"] = int((f20m > 0).sum())
out["mrvl"]["excess_le_-5_fwd20_n"] = int(len(f20m))
out["mrvl"]["excess_le_-5_fwd20_median_pct"] = round(float(f20m.median() * 100), 2) if len(f20m) else None

# ---- 4. 米10年 2日で大幅上昇、5%台定着 ----
tnx = px["^TNX"].dropna()
d1 = tnx.diff()
d2 = tnx.diff(2)
irx = px["^IRX"].dropna()
fvx = px["^FVX"].dropna()
tyx = px["^TYX"].dropna()
sd250 = d1.iloc[-251:-1].std()
ev2 = d2[(d2 >= d2.iloc[-1]) & (d2.index < ASOF - pd.Timedelta(days=3))]
ev2 = ev2[ev2.index >= "2000-01-01"]
# 重複を除く(10営業日以内の連続は最初だけ)
keep = []
for t in ev2.index:
    if not keep or (t - keep[-1]).days > 14:
        keep.append(t)
f20spx = fwd("^GSPC", 20).reindex(keep).dropna()
f20tnx = (tnx.shift(-20) - tnx).reindex(keep).dropna()
spx2 = px["^GSPC"].pct_change(2)
out["rates"] = {
    "tnx_last": round(float(tnx.iloc[-1]), 3),
    "tnx_1d_bp": round(float(d1.iloc[-1] * 100), 1),
    "tnx_2d_bp": round(float(d2.iloc[-1] * 100), 1),
    "tnx_1m_bp": round(float((tnx.iloc[-1] - tnx.iloc[-22]) * 100), 1),
    "tnx_sigma_1d": round(float(d1.iloc[-1] / sd250), 2),
    "irx_last": round(float(irx.iloc[-1]), 3), "irx_1d_bp": round(float(irx.diff().iloc[-1] * 100), 1),
    "fvx_last": round(float(fvx.iloc[-1]), 3), "fvx_1d_bp": round(float(fvx.diff().iloc[-1] * 100), 1),
    "tyx_last": round(float(tyx.iloc[-1]), 3), "tyx_1d_bp": round(float(tyx.diff().iloc[-1] * 100), 1),
    "tnx_max_since": None,
    "spx_2d_pct": round(float(spx2.iloc[-1] * 100), 2),
    "events_2d_ge_today_n": len(keep),
    "events_dates_recent": [str(x.date()) for x in keep[-8:]],
    "events_fwd20_spx_up": int((f20spx > 0).sum()), "events_fwd20_spx_n": int(len(f20spx)),
    "events_fwd20_spx_median_pct": round(float(f20spx.median() * 100), 2) if len(f20spx) else None,
    "events_fwd20_tnx_further_up": int((f20tnx > 0).sum()),
}
hi = tnx[tnx >= tnx.iloc[-1]]
hi = hi[hi.index < ASOF]
out["rates"]["tnx_max_since"] = str(hi.index[-1].date()) if len(hi) else "2000以降最高"
# 株とのつながり: 2日で 10年 +15bp 以上 かつ S&P500 2日で上昇
ev3 = [t for t in keep if spx2.get(t, np.nan) > 0]
f3 = fwd("^GSPC", 20).reindex(ev3).dropna()
out["rates"]["events_with_spx_up_n"] = len(ev3)
out["rates"]["events_with_spx_up_dates"] = [str(x.date()) for x in ev3]
out["rates"]["events_with_spx_up_fwd20_up"] = int((f3 > 0).sum())
out["rates"]["events_with_spx_up_fwd20_median_pct"] = round(float(f3.median() * 100), 2) if len(f3) else None

# ---- 5. ヘルスケア上昇・テック下落・金利上昇の組み合わせ ----
xv, xk = r("XLV"), r("XLK")
y = pd.concat({"xlv": xv, "xlk": xk, "tnx": d1, "spx": spx}, axis=1).dropna()
c5 = (y.xlv >= 0.01) & (y.xlk <= -0.003) & (y.tnx >= 0.03)
e5 = y[c5]
h5 = e5.index[e5.index < ASOF]
f20v = (fwd("XLV", 20) - fwd("XLK", 20)).reindex(h5).dropna()
relvk = (px["XLV"] / px["XLK"]).dropna()
out["hc"] = {
    "xlv_today": round(float(y.xlv.iloc[-1] * 100), 2), "xlk_today": round(float(y.xlk.iloc[-1] * 100), 2),
    "today_match": bool(c5.iloc[-1]),
    "n_events": int(len(h5)),
    "dates_recent": [str(x.date()) for x in h5[-8:]],
    "fwd20_xlv_beats_xlk": int((f20v > 0).sum()), "fwd20_n": int(len(f20v)),
    "fwd20_median_rel_pct": round(float(f20v.median() * 100), 2) if len(f20v) else None,
    "xlv_xlk_rel_1m_pct": round(float(relvk.pct_change(21).iloc[-1] * 100), 2),
    "xlv_xlk_rel_3m_pct": round(float(relvk.pct_change(63).iloc[-1] * 100), 2),
    "xlv_xlk_rel_3m_pctile": round(float((relvk.pct_change(63).dropna() <= relvk.pct_change(63).iloc[-1]).mean() * 100), 1),
    "corr60_xlv_tnx": round(float(y.xlv.iloc[-60:].corr(y.tnx.iloc[-60:])), 2),
    "corr60_xlk_tnx": round(float(y.xlk.iloc[-60:].corr(y.tnx.iloc[-60:])), 2),
    "sector_1d": {t: snap[t]["chg_pct"] for t in ["XLV", "XLK", "XLF", "XLP", "XLE", "XLI", "XLU"] if t in snap},
}

# ---- 5b. ディフェンシブ3業種がそろって +1% 以上、テック下落、10年金利上昇 ----
yy = pd.concat({"xlv": xv, "xlp": r("XLP"), "xlu": r("XLU"), "xlk": xk, "tnx": d1, "spx": spx}, axis=1).dropna()
c6 = (yy.xlv >= 0.01) & (yy.xlp >= 0.01) & (yy.xlu >= 0.01) & (yy.xlk < 0) & (yy.tnx > 0)
h6 = yy.index[c6 & (yy.index < ASOF)]
f6s = fwd("^GSPC", 20).reindex(h6).dropna()
f6k = fwd("XLK", 20).reindex(h6).dropna()
f6d = (fwd("XLV", 20) - fwd("XLK", 20)).reindex(h6).dropna()
c6b = (yy.xlv >= 0.01) & (yy.xlp >= 0.01) & (yy.xlu >= 0.01) & (yy.xlk < 0)
out["hc"]["def3_tech_down_yield_up"] = {
    "today_match": bool(c6.iloc[-1]), "n": int(len(h6)), "dates": [str(x.date()) for x in h6],
    "fwd20_spx_up": int((f6s > 0).sum()), "fwd20_spx_median_pct": round(float(f6s.median() * 100), 2) if len(f6s) else None,
    "fwd20_xlk_up": int((f6k > 0).sum()), "fwd20_xlk_median_pct": round(float(f6k.median() * 100), 2) if len(f6k) else None,
    "fwd20_xlv_beats_xlk": int((f6d > 0).sum()),
    "n_without_yield_cond": int((c6b & (yy.index < ASOF)).sum()),
}
# マーベルの日中の値動き
o = d[(d.ticker == "MRVL")].set_index("date").sort_index().iloc[-2:]
out["mrvl"]["ohlc_last2"] = o[["open", "high", "low", "close", "volume"]].round(2).reset_index().astype(str).values.tolist()
vol = d[(d.ticker == "MRVL")].set_index("date").sort_index()["volume"]
out["mrvl"]["vol_vs_20d"] = round(float(vol.iloc[-1] / vol.iloc[-21:-1].mean()), 2)
for t in ["NVDA", "GOOGL", "SNDK", "^SOX"]:
    o = d[(d.ticker == t)].set_index("date").sort_index().iloc[-1]
    out.setdefault("ohlc_today", {})[t] = {k: round(float(o[k]), 2) for k in ["open", "high", "low", "close"]}

json.dump(out, open("insights/data/analysis/2026-12-03.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))

# ---- 追加: マーベルの「寄り付き-5%以下から引けで前日比プラス」の過去例 ----
m = d[d.ticker == "MRVL"].set_index("date").sort_index()
m["pc"] = m["close"].shift(1)
gap = m["open"] / m["pc"] - 1
rev = m[(gap <= -0.05) & (m["close"] >= m["pc"])]
fm20 = fwd("MRVL", 20).reindex(rev.index)
fm5 = fwd("MRVL", 5).reindex(rev.index)
out["mrvl"]["gap_reversal"] = {
    "today_gap_pct": round(float(gap.iloc[-1] * 100), 2),
    "today_low_vs_prev_pct": round(float(m["low"].iloc[-1] / m["pc"].iloc[-1] * 100 - 100), 2),
    "n_ex_today": int((rev.index < ASOF).sum()),
    "dates": [str(x.date()) for x in rev.index if x < ASOF],
    "fwd5_up": int((fm5.loc[rev.index < ASOF].dropna() > 0).sum()),
    "fwd20_up": int((fm20.loc[rev.index < ASOF].dropna() > 0).sum()),
    "fwd20_n": int(fm20.loc[rev.index < ASOF].dropna().size),
    "fwd20_median_pct": round(float(fm20.loc[rev.index < ASOF].dropna().median() * 100), 2),
    "n_gap_le_-5": int((gap.loc[:ASOF] <= -0.05).sum()),
}
# 同じ形(寄り-5%以下→引けプラス)を半導体主要銘柄全体で
rows = []
for t in ["NVDA", "AMD", "MU", "AVGO", "TSM", "MRVL", "ASML", "ARM", "SNDK", "WDC", "STX", "DELL", "ORCL"]:
    if t not in px:
        continue
    x = d[d.ticker == t].set_index("date").sort_index()
    pc = x["close"].shift(1)
    g = x["open"] / pc - 1
    ev = x.index[(g <= -0.05) & (x["close"] >= pc) & (x.index < ASOF)]
    f = fwd(t, 20).reindex(ev).dropna()
    rows.append((t, len(ev), int((f > 0).sum()), len(f), float(f.median()) if len(f) else np.nan))
tot_n = sum(r_[3] for r_ in rows)
tot_up = sum(r_[2] for r_ in rows)
allmed = np.nanmedian(np.concatenate([fwd(r_[0], 20).reindex(
    d[d.ticker == r_[0]].set_index("date").sort_index().pipe(lambda x: x.index[((x["open"] / x["close"].shift(1) - 1) <= -0.05) & (x["close"] >= x["close"].shift(1)) & (x.index < ASOF)])).dropna().values for r_ in rows]))
out["mrvl"]["gap_reversal_peers"] = {"per_ticker": rows, "total_n": tot_n, "total_fwd20_up": tot_up,
                                     "pooled_fwd20_median_pct": round(float(allmed * 100), 2)}

# ---- 追加: 実質金利と期待インフレ(FRED) ----
fr = pd.read_parquet("/tmp/market-data/fred.parquet")
fr["date"] = pd.to_datetime(fr["date"])
fw = fr.pivot(index="date", columns="series", values="value").sort_index()
real, bei = fw["DFII10"].dropna(), fw["T10YIE"].dropna()
def chg(s, days):
    a = s.iloc[-1]; b = s.loc[:s.index[-1] - pd.Timedelta(days=days)].iloc[-1]
    return round(float((a - b) * 100), 1)
hr = real[real >= real.iloc[-1]]
out["real_bei"] = {
    "dfii10_last": float(real.iloc[-1]), "dfii10_date": str(real.index[-1].date()),
    "dfii10_1m_bp": chg(real, 30), "dfii10_3m_bp": chg(real, 91),
    "dfii10_high_since": str(hr.index[-2].date()) if len(hr) > 1 else "取得データで最高",
    "t10yie_last": float(bei.iloc[-1]), "t10yie_date": str(bei.index[-1].date()),
    "t10yie_1m_bp": chg(bei, 30), "t10yie_3m_bp": chg(bei, 91),
    "t10yie_low_since": str(bei[bei <= bei.iloc[-1]].index[-2].date()) if (bei <= bei.iloc[-1]).sum() > 1 else None,
}
dgs2 = fw["DGS2"].dropna()
out["real_bei"]["dgs2_last"] = float(dgs2.iloc[-1]); out["real_bei"]["dgs2_date"] = str(dgs2.index[-1].date())
out["real_bei"]["dgs2_1m_bp"] = chg(dgs2, 30)

json.dump(out, open("insights/data/analysis/2026-12-03.json", "w"), ensure_ascii=False, indent=1, default=str)
