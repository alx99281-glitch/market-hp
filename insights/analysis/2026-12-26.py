"""2026-12-26 週末版(米国12/25休場)の分析。データは12/24(木)NY引けまで。"""
import json
import numpy as np
import pandas as pd

D = pd.read_parquet("/tmp/market-data/daily.parquet")
D["date"] = pd.to_datetime(D["date"])
F = pd.read_parquet("/tmp/market-data/fred.parquet")
F["date"] = pd.to_datetime(F["date"])
out = {}


def s(t):
    x = D[D.ticker == t].set_index("date")["close"].dropna().sort_index()
    return x[~x.index.duplicated()]


def at(x, d):
    x = x[x.index <= pd.Timestamp(d)]
    return float(x.iloc[-1]) if len(x) else np.nan


# 1. 輸出規制法案: 12/18(上院可決後・下院採決前の金曜)→12/24 の騰落
chips = ["^SOX", "SMH", "NVDA", "AMD", "AVGO", "MRVL", "MU", "ASML", "TSM", "8035.T", "6857.T",
         "2330.TW", "000660.KS", "005930.KS", "^GSPC", "^NDX"]
rows = {}
for t in chips:
    x = s(t)
    rows[t] = {"12/18": at(x, "2026-12-18"), "last": at(x, "2026-12-25"),
               "last_date": str(x.index.max().date()),
               "chg_pct": round((at(x, "2026-12-25") / at(x, "2026-12-18") - 1) * 100, 2),
               "chg_1m_pct": round((at(x, "2026-12-25") / at(x, "2026-11-24") - 1) * 100, 2)}
out["chip_bill_moves"] = rows
equip = ["ASML", "8035.T", "6857.T"]
design = ["NVDA", "AMD", "AVGO", "MRVL"]
out["chip_bill_groups"] = {
    "equipment_avg": round(np.mean([rows[t]["chg_pct"] for t in equip]), 2),
    "designers_avg": round(np.mean([rows[t]["chg_pct"] for t in design]), 2),
}
# 日次の動き(12/19〜12/24)
daily = {}
for t in ["^SOX", "NVDA", "ASML", "8035.T", "6857.T", "MU"]:
    x = s(t)
    x = x[(x.index >= "2026-12-18")]
    daily[t] = {str(k.date()): round(v * 100, 2) for k, v in x.pct_change().dropna().items()}
out["chip_daily"] = daily

# 2. ドル円の年末→1月末の季節性
jpy = s("JPY=X")
n225 = s("^N225")
seas = []
for y in range(2000, 2026):
    a = at(jpy, f"{y}-12-24")
    b = at(jpy, f"{y+1}-01-31")
    na = at(n225, f"{y}-12-24")
    nb = at(n225, f"{y+1}-01-31")
    # 12/24時点の1年変化
    py = at(jpy, f"{y-1}-12-24") if y > 2000 else np.nan
    seas.append({"year": y, "usdjpy_1224": round(a, 2), "jan_chg_pct": round((b / a - 1) * 100, 2),
                 "nikkei_chg_pct": round((nb / na - 1) * 100, 2),
                 "usdjpy_1y_pct_before": round((a / py - 1) * 100, 2) if py == py else None})
sdf = pd.DataFrame(seas)
out["yen_seasonality"] = seas
out["yen_summary"] = {
    "n": len(sdf), "yen_stronger_count": int((sdf.jan_chg_pct < 0).sum()),
    "median": round(sdf.jan_chg_pct.median(), 2), "mean": round(sdf.jan_chg_pct.mean(), 2),
    "last10_yen_stronger": int((sdf.tail(10).jan_chg_pct < 0).sum()),
    "last10_median": round(sdf.tail(10).jan_chg_pct.median(), 2),
}
weak = sdf[sdf.usdjpy_1y_pct_before > 5]
out["yen_after_weak_year"] = {"n": len(weak), "years": weak.year.tolist(),
                              "yen_stronger": int((weak.jan_chg_pct < 0).sum()),
                              "median": round(weak.jan_chg_pct.median(), 2),
                              "rows": weak[["year", "usdjpy_1y_pct_before", "jan_chg_pct", "nikkei_chg_pct"]].values.tolist()}
up = sdf[sdf.jan_chg_pct < 0]
dn = sdf[sdf.jan_chg_pct >= 0]
out["nikkei_by_yen"] = {"yen_stronger_nikkei_median": round(up.nikkei_chg_pct.median(), 2),
                        "yen_stronger_nikkei_up": int((up.nikkei_chg_pct > 0).sum()), "n_stronger": len(up),
                        "yen_weaker_nikkei_median": round(dn.nikkei_chg_pct.median(), 2),
                        "yen_weaker_nikkei_up": int((dn.nikkei_chg_pct > 0).sum()), "n_weaker": len(dn),
                        "corr": round(sdf.jan_chg_pct.corr(sdf.nikkei_chg_pct), 2)}
out["usdjpy_now"] = {"last": round(float(jpy.iloc[-1]), 2), "last_date": str(jpy.index[-1].date()),
                     "1y_pct": round((jpy.iloc[-1] / at(jpy, "2025-12-24") - 1) * 100, 2),
                     "max_2026": round(float(jpy["2026"].max()), 2),
                     "max_2026_date": str(jpy["2026"].idxmax().date()),
                     "since_1986_high_check": round(float(jpy.max()), 2)}
out["nikkei_1225"] = {"close": round(at(n225, "2026-12-25"), 2), "chg_pct": round((at(n225, "2026-12-25") / at(n225, "2026-12-24") - 1) * 100, 2)}

# 3. 2027年の強気コンセンサス: S&P500の年間騰落の分布(2000〜2025)と条件
spx = s("^GSPC")
tnx = s("^TNX")
dgs2 = F[F.series == "DGS2"].set_index("date")["value"].dropna().sort_index()
yr = []
for y in range(2000, 2026):
    a = at(spx, f"{y-1}-12-31")
    b = at(spx, f"{y}-12-31")
    if y == 2000:
        a = float(spx.iloc[0])  # 2000年最初の終値
    t0 = at(tnx, f"{y-1}-12-31") if y > 2000 else float(tnx.iloc[0])
    d2 = at(dgs2, f"{y-1}-12-31") - at(dgs2, f"{y-2}-12-31")
    yr.append({"year": y, "ret_pct": round((b / a - 1) * 100, 2), "tnx_start": round(t0, 2),
               "dgs2_chg_prior_bp": round(d2 * 100, 0)})
ydf = pd.DataFrame(yr)
spx_now = at(spx, "2026-12-24")
tgt = 8600
implied = (tgt / spx_now - 1) * 100
out["consensus"] = {"spx_1224": round(spx_now, 2), "median_target_reported": tgt,
                    "implied_from_1224_pct": round(implied, 2),
                    "spx_ytd_2026_pct": round((spx_now / at(spx, "2025-12-31") - 1) * 100, 2)}
out["spx_years"] = yr
out["spx_years_summary"] = {
    "n": len(ydf), "ge_implied": int((ydf.ret_pct >= implied).sum()),
    "ge_implied_years": ydf[ydf.ret_pct >= implied].year.tolist(),
    "neg": int((ydf.ret_pct < 0).sum()), "median": round(ydf.ret_pct.median(), 2)}
hi = ydf[ydf.tnx_start >= 4.5]
out["tnx_start_ge_4.5"] = {"n": len(hi), "rows": hi[["year", "tnx_start", "ret_pct"]].values.tolist(),
                           "ge_implied": int((hi.ret_pct >= implied).sum())}
hk = ydf[ydf.dgs2_chg_prior_bp >= 50]
out["dgs2_rose_prior_year_ge50bp"] = {"n": len(hk), "rows": hk[["year", "dgs2_chg_prior_bp", "ret_pct"]].values.tolist(),
                                      "ge_implied": int((hk.ret_pct >= implied).sum()),
                                      "median": round(hk.ret_pct.median(), 2)}
out["dgs2_2026_chg_bp"] = round((at(dgs2, "2026-12-24") - at(dgs2, "2025-12-31")) * 100, 0)
out["dgs2_last"] = [str(dgs2.index[-1].date()), float(dgs2.iloc[-1])]
out["tnx_last"] = [str(tnx.index[-1].date()), float(tnx.iloc[-1])]

json.dump(out, open("insights/data/analysis/2026-12-26.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float)[:6000])
