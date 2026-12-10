"""分析の視点 2026-12-11号(対象: 2026-12-10 の米国市場)

1. 株の急落と長期金利: S&P500が-2.5%以下の日に10年金利が下がった日/上がった日の比較と、その後のリターン
2. Nscaleの工事停止: ネオクラウド・AIインフラ vs AIに払う側(ハイパースケーラー) vs ブロードコム
3. ブロードコムの「独り高」: SOX急落日にAVGOが上げた日の過去事例
4. 高値から約10%の調整: 引き締め局面(3か月物上昇)での-10%到達とその後
5. 業種の内訳: ディフェンシブ、住宅、銀行、小型株と金利の組み合わせ
"""
import json
import sys
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
OUT = "insights/data/analysis/2026-12-11.json"
ASOF = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-12-10")

d = pd.read_parquet(D + "daily.parquet")
d["date"] = pd.to_datetime(d["date"])
d = d[d.date <= ASOF]
px = d.pivot_table(index="date", columns="ticker", values="close").sort_index()
r = px.pct_change(fill_method=None) * 100
res = {"asof": str(ASOF.date())}


def last(t):
    s = px[t].dropna()
    return {"date": str(s.index[-1].date()), "close": round(float(s.iloc[-1]), 3),
            "chg_pct": round(float((s.iloc[-1] / s.iloc[-2] - 1) * 100), 2)}


snap = ["^GSPC", "^DJI", "^NDX", "^IXIC" if "^IXIC" in px else "QQQ", "^SOX", "RSP", "^RUT", "^VIX", "^VIX9D", "^VIX3M",
        "^TNX", "^FVX", "^IRX", "^TYX", "^MOVE", "JPY=X", "DX-Y.NYB", "GC=F", "SI=F", "CL=F", "BTC-USD", "AVGO", "NVDA",
        "MU", "MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRWV", "NBIS", "ANT", "ITB", "XHB", "KRE", "XLP", "XLV", "XLU",
        "XLK", "XLF", "XLI", "XLE", "XLY", "XLC", "XLB", "XLRE", "IGV", "SMH", "SNDK", "WDC", "STX", "AMD", "TSM", "HYG",
        "LQD", "TLT", "IWM", "NKD=F", "ES=F", "EWJ", "DXJ", "ARKK", "MRVL", "DELL", "ARM", "TSLA", "AAPL", "CIBR",
        "MSTR", "URA", "COPX", "HG=F", "IBIT", "^STOXX50E", "^N225"]
res["last"] = {t: last(t) for t in snap if t in px}
# 金利はbp
for t in ["^TNX", "^FVX", "^IRX", "^TYX"]:
    s = px[t].dropna()
    res["last"][t]["chg_bp"] = round(float((s.iloc[-1] - s.iloc[-2]) * 100), 1)

spx = px["^GSPC"].dropna()
tnx = px["^TNX"].dropna()

# ---- 1. 急落日と金利 ----
df = pd.DataFrame({"spx": spx, "tnx": tnx}).dropna()
df["r"] = df.spx.pct_change() * 100
df["dy"] = df.tnx.diff() * 100
for h in (5, 20, 60):
    df[f"f{h}"] = (df.spx.shift(-h) / df.spx - 1) * 100
big = df[(df.r <= -2.5) & (df.index >= "2000-01-01")]
today = df.iloc[-1]


def stats(x, h):
    x = x[f"f{h}"].dropna()
    return {"n": int(len(x)), "up": int((x > 0).sum()), "median": round(float(x.median()), 2) if len(x) else None}


grp = {}
for name, sub in [("yield_down", big[big.dy < 0]), ("yield_up", big[big.dy >= 0])]:
    sub = sub.iloc[:-1] if sub.index[-1:].equals(df.index[-1:]) else sub
    grp[name] = {"n_days": int(len(sub)), **{f"f{h}": stats(sub, h) for h in (5, 20, 60)}}
grp["share_yield_down_pct"] = round(float((big.dy < 0).mean() * 100), 1)
# 2022以降(引き締め局面)
b22 = big[big.index >= "2022-01-01"]
grp["since2022"] = {"n": int(len(b22)), "yield_down": int((b22.dy < 0).sum())}
b26 = big[big.index >= "2026-01-01"]
grp["y2026"] = {"n": int(len(b26)), "dates": [str(x.date()) for x in b26.index],
                "r": [round(float(x), 2) for x in b26.r], "dy": [round(float(x), 1) for x in b26.dy]}
grp["today"] = {"r": round(float(today.r), 2), "dy": round(float(today.dy), 1)}
# 株-2.5%以下 かつ 10年金利-1bp以下 かつ 3か月物が3か月で+25bp以上(引き締め中)
irx = px["^IRX"].dropna()
df["irx3m"] = (irx - irx.shift(63)).reindex(df.index) * 100
tight = big[(big.dy < 0)].join(df[["irx3m"]], rsuffix="_") if False else df.loc[big.index]
tight = tight[(tight.dy < 0) & (tight.irx3m >= 25)]
tight_hist = tight.iloc[:-1] if len(tight) and tight.index[-1] == df.index[-1] else tight
grp["tightening_yield_down"] = {"n_days": int(len(tight_hist)),
                                "dates": [str(x.date()) for x in tight_hist.index][-15:],
                                **{f"f{h}": stats(tight_hist, h) for h in (20, 60)},
                                "today_irx3m_bp": round(float(df.irx3m.iloc[-1]), 1)}
res["selloff_vs_yields"] = grp

# ---- 2. AIのお金の流れ ----
groups = {
    "neocloud": ["CRWV", "NBIS"],
    "payers": ["MSFT", "GOOGL", "AMZN", "META"],
    "memory": ["MU", "SNDK", "WDC", "STX"],
    "gpu_infra": ["NVDA", "AMD", "TSM", "MRVL", "ARM", "DELL"],
    "oracle": ["ORCL"],
    "anthropic": ["ANT"],
    "avgo": ["AVGO"],
}
g = {}
for k, ts in groups.items():
    ts = [t for t in ts if t in px]
    one = r[ts].iloc[-1]
    five = (px[ts].iloc[-1] / px[ts].iloc[-6] - 1) * 100
    hi = (px[ts].iloc[-1] / px[ts].iloc[-252:].max() - 1) * 100
    g[k] = {"tickers": ts, "d1": {t: round(float(one[t]), 2) for t in ts},
            "d1_avg": round(float(one.mean()), 2), "d5_avg": round(float(five.dropna().mean()), 2),
            "from_1y_high": {t: round(float(hi[t]), 1) for t in ts}}
res["ai_money"] = g
# ネオクラウド(CRWV)の高値からの下落、60日のSPY相関とベータ
for t in ["CRWV", "NBIS", "ORCL", "NVDA"]:
    s = r[[t, "^GSPC"]].dropna().iloc[-60:]
    b = np.cov(s[t], s["^GSPC"])[0, 1] / s["^GSPC"].var()
    res["ai_money"].setdefault("beta60", {})[t] = round(float(b), 2)
    res["ai_money"].setdefault("beta_expected", {})[t] = round(float(b * r["^GSPC"].iloc[-1]), 2)

# ---- 3. ブロードコム独り高 ----
a = pd.DataFrame({"avgo": r["AVGO"], "sox": r["^SOX"], "spx": r["^GSPC"]}).dropna()
a["gap"] = a.avgo - a.sox
pa = px["AVGO"]
for h in (5, 20):
    a[f"f{h}"] = (pa.shift(-h) / pa - 1).reindex(a.index) * 100
    a[f"s{h}"] = (px["^SOX"].shift(-h) / px["^SOX"] - 1).reindex(a.index) * 100
cond = a[(a.avgo > 0) & (a.sox <= -2.5)]
hist = cond.iloc[:-1] if cond.index[-1] == a.index[-1] else cond
res["avgo"] = {
    "today": {k: round(float(a.iloc[-1][k]), 2) for k in ["avgo", "sox", "spx", "gap"]},
    "gap_pct_rank_since2010": round(float((a.loc["2010":].gap < a.gap.iloc[-1]).mean() * 100), 2),
    "n_avgo_up_sox_down2_5": int(len(hist)),
    "dates": [str(x.date()) for x in hist.index],
    "f5_avgo_up": int((hist.f5 > 0).sum()), "f20_avgo_up": int((hist.f20.dropna() > 0).sum()),
    "f20_n": int(hist.f20.notna().sum()),
    "f20_avgo_beats_sox": int(((hist.f20 - hist.s20).dropna() > 0).sum()),
    "f20_median": round(float(hist.f20.median()), 2) if len(hist) else None,
    "from_1y_high": round(float((pa.iloc[-1] / pa.iloc[-252:].max() - 1) * 100), 1),
    "nvda_from_1y_high": round(float((px["NVDA"].iloc[-1] / px["NVDA"].iloc[-252:].max() - 1) * 100), 1),
    "avgo_vs_nvda_ytd": {t: round(float((px[t].iloc[-1] / px[t].loc[:"2025-12-31"].iloc[-1] - 1) * 100), 1)
                         for t in ["AVGO", "NVDA", "^SOX"]},
}

# ---- 4. 高値からの調整 ----
peak = spx.cummax()
dd = (spx / peak - 1) * 100
res["drawdown"] = {"today_pct": round(float(dd.iloc[-1]), 2), "peak": round(float(peak.iloc[-1]), 2),
                   "peak_date": str(spx[spx == peak.iloc[-1]].index[-1].date())}
# 高値から-9%以下に初めて入った日(前回の高値更新から最初)を抽出
ev = []
inzone = False
for dt, v in dd.loc["1990":].items():
    if v > -2:
        inzone = False
    if (not inzone) and v <= -9:
        ev.append(dt)
        inzone = True
rows = []
for dt in ev:
    i = spx.index.get_loc(dt)
    f = {h: (float(spx.iloc[i + h] / spx.iloc[i] - 1) * 100 if i + h < len(spx) else None) for h in (20, 60, 120)}
    mx = float(dd.iloc[i:i + 250].min())
    ir = irx.reindex(spx.index).ffill()
    irchg = float((ir.iloc[i] - ir.iloc[max(0, i - 126)]) * 100)
    rows.append({"date": str(dt.date()), "f20": f[20], "f60": f[60], "f120": f[120],
                 "max_dd_next_250d": round(mx, 1), "irx_6m_bp": round(irchg, 0)})
dfe = pd.DataFrame(rows)
hist_e = dfe[dfe.date < str(ASOF.date())]
res["drawdown"]["episodes"] = rows
res["drawdown"]["n"] = int(len(hist_e))
for lab, sub in [("all", hist_e), ("tightening", hist_e[hist_e.irx_6m_bp >= 25]), ("other", hist_e[hist_e.irx_6m_bp < 25])]:
    res["drawdown"][lab] = {
        "n": int(len(sub)),
        "f60_up": int((sub.f60.dropna() > 0).sum()), "f60_n": int(sub.f60.notna().sum()),
        "f60_median": round(float(sub.f60.median()), 2) if sub.f60.notna().any() else None,
        "deeper_than_20": int((sub.max_dd_next_250d <= -20).sum()),
        "dates": sub.date.tolist(),
    }
res["drawdown"]["today_irx_6m_bp"] = round(float((irx.iloc[-1] - irx.iloc[-127]) * 100), 1)

# ---- 5. 業種の内訳 ----
sec = ["XLK", "XLY", "XLC", "XLF", "XLI", "XLB", "XLE", "XLP", "XLV", "XLU", "XLRE", "ITB", "KRE", "IWM", "RSP", "IGV",
       "SMH", "HYG", "LQD", "TLT", "GC=F", "BTC-USD"]
sec = [t for t in sec if t in px]
res["sectors"] = {t: round(float(r[t].iloc[-1]), 2) for t in sec}
# 各業種のその日の動きを、60日のS&P500ベータで期待値と比べる
res["sectors_vs_beta"] = {}
for t in sec:
    s = r[[t, "^GSPC"]].dropna().iloc[-61:-1]
    b = np.cov(s[t], s["^GSPC"])[0, 1] / s["^GSPC"].var()
    res["sectors_vs_beta"][t] = {"beta60": round(float(b), 2), "resid": round(float(r[t].iloc[-1] - b * r["^GSPC"].iloc[-1]), 2)}
# ディフェンシブ(XLP,XLV,XLU)も下げたか
deff = r[["XLP", "XLV", "XLU"]].iloc[-1].mean()
res["defensive_avg"] = round(float(deff), 2)
# S&P500-2.5%以下でディフェンシブ平均も-1.5%以下だった割合
q = pd.DataFrame({"spx": r["^GSPC"], "def": r[["XLP", "XLV", "XLU"]].mean(axis=1)}).dropna()
qb = q[q.spx <= -2.5]
res["defensive_share_when_spx_m25"] = {"n": int(len(qb)), "def_le_m15": int((qb["def"] <= -1.5).sum()),
                                       "today_def": round(float(deff), 2)}
# ITBと10年金利: 最近60日の相関
s = pd.DataFrame({"itb": r["ITB"], "dy": px["^TNX"].diff() * 100}).dropna().iloc[-60:]
res["itb_yield_corr60"] = round(float(s.corr().iloc[0, 1]), 2)

# VIX term
v = px[["^VIX", "^VIX9D", "^VIX3M"]].dropna()
res["vix"] = {"vix": round(float(v["^VIX"].iloc[-1]), 2), "vix9d": round(float(v["^VIX9D"].iloc[-1]), 2),
              "vix3m": round(float(v["^VIX3M"].iloc[-1]), 2),
              "vix_over_vix3m": round(float(v["^VIX"].iloc[-1] / v["^VIX3M"].iloc[-1]), 3)}

json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:12000])

# ---- 追加: 株のボラと金利のボラ、クロスアセット ----
x = pd.DataFrame({"spx": r["^GSPC"], "vix": r["^VIX"], "move": r["^MOVE"], "dxy": r["DX-Y.NYB"], "gold": r["GC=F"],
                  "btc": r["BTC-USD"], "dy": px["^TNX"].diff() * 100}).loc["2003":]
xv = x.dropna(subset=["vix", "move"])
c1 = xv[(xv.vix >= 20) & (xv.move < 0)]
res["vix_up_move_down"] = {"n_vix_ge20": int((xv.vix >= 20).sum()), "n_with_move_down": int(len(c1)),
                           "dates_recent": [str(t.date()) for t in c1.index][-10:]}
# VIX/VIX3M の逆転はいつ以来
v = px[["^VIX", "^VIX3M"]].dropna()
ratio = v["^VIX"] / v["^VIX3M"]
prev_inv = ratio.iloc[:-1][ratio.iloc[:-1] > 1]
res["vix_inversion"] = {"today": round(float(ratio.iloc[-1]), 3),
                        "prev_inverted_date": str(prev_inv.index[-1].date()) if len(prev_inv) else None,
                        "n_inverted_2026": int((ratio.loc["2026"] > 1).sum())}
# ドル高・金安・株安の同時発生
xc = x.dropna(subset=["spx", "dxy", "gold"])
c2 = xc[(xc.spx <= -2.5) & (xc.dxy >= 0.7) & (xc.gold <= -2)]
res["cash_dash"] = {"n_spx_m25": int((xc.spx <= -2.5).sum()), "n_with_dxy_up_gold_down": int(len(c2)),
                    "dates": [str(t.date()) for t in c2.index]}
fwd = []
for t in c2.index[:-1]:
    i = spx.index.get_loc(t)
    if i + 20 < len(spx):
        fwd.append(float(spx.iloc[i + 20] / spx.iloc[i] - 1) * 100)
res["cash_dash"]["f20"] = [round(f, 2) for f in fwd]
# 中央値: S&P -2.5%以下の日の10年金利の変化
res["selloff_vs_yields"]["median_dy_big_days"] = round(float(big.dy.median()), 1)
res["selloff_vs_yields"]["pct_days_abs_dy_le1"] = round(float((big.dy.abs() <= 1).mean() * 100), 1)
# ドローダウンの推移
res["drawdown"]["min_since_peak"] = round(float(dd.loc[res["drawdown"]["peak_date"]:].min()), 2)
res["drawdown"]["min_date"] = str(dd.loc[res["drawdown"]["peak_date"]:].idxmin().date())
res["drawdown"]["dd_2026_11_20"] = round(float(dd.loc["2026-11-20"]), 2)
# ネオクラウドの5日
for t in ["CRWV", "NBIS", "ANT", "AVGO", "META", "NVDA"]:
    s = px[t].dropna()
    res["ai_money"].setdefault("d5", {})[t] = round(float((s.iloc[-1] / s.iloc[-6] - 1) * 100), 2)
# ドル円と株安
res["usdjpy_on_big_days"] = {"median_jpy_chg_pct": round(float(r["JPY=X"].reindex(big.index).median()), 2),
                             "share_yen_weaker_pct": round(float((r["JPY=X"].reindex(big.index) > 0).mean() * 100), 1)}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
for k in ["vix_up_move_down", "vix_inversion", "cash_dash", "usdjpy_on_big_days"]:
    print(k, res[k])
print(res["selloff_vs_yields"]["median_dy_big_days"], res["selloff_vs_yields"]["pct_days_abs_dy_le1"],
      res["drawdown"]["min_since_peak"], res["drawdown"]["min_date"], res["drawdown"]["dd_2026_11_20"], res["ai_money"]["d5"])
