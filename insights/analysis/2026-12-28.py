"""2026-12-28 週末版(米国は12/24半日取引の後、12/25休場)。データは12/24 NY引け、東京は12/25引けまで。"""
import json
import numpy as np
import pandas as pd

D = pd.read_parquet("/tmp/market-data/daily.parquet")
D["date"] = pd.to_datetime(D["date"])
F = pd.read_parquet("/tmp/market-data/fred.parquet")
F["date"] = pd.to_datetime(F["date"])
J = pd.read_parquet("daily-review/data/prices_jp.parquet")
J["date"] = pd.to_datetime(J["date"])
out = {}


def s(t, src=D):
    x = src[src.ticker == t].set_index("date")["close"].dropna().sort_index()
    return x[~x.index.duplicated()]


def fr(sid):
    x = F[F.series == sid].set_index("date")["value"].dropna().sort_index()
    return x[~x.index.duplicated()]


def at(x, d):
    x = x[x.index <= pd.Timestamp(d)]
    return float(x.iloc[-1]) if len(x) else np.nan


# 1. 「署名する」報道(12/24 米国時間)後の最初の東京(12/25)
eq = {"8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "6920.T": "レーザーテック",
      "7735.T": "SCREEN", "6146.T": "ディスコ", "^N225": "日経平均"}
r = {}
for t, nm in eq.items():
    x = s(t, J)
    r[t] = {"name": nm,
            "d1225_pct": round((at(x, "2026-12-25") / at(x, "2026-12-24") - 1) * 100, 2),
            "d1218_1225_pct": round((at(x, "2026-12-25") / at(x, "2026-12-18") - 1) * 100, 2),
            "d1222_1223_pct": round((at(x, "2026-12-23") / at(x, "2026-12-19") - 1) * 100, 2),
            "close_1225": at(x, "2026-12-25")}
out["chip_sign_tokyo"] = r
eqs = ["8035.T", "6857.T", "6920.T", "7735.T", "6146.T"]
out["chip_sign_equip_avg_1225"] = round(np.mean([r[t]["d1225_pct"] for t in eqs]), 2)
out["chip_sign_equip_avg_1218_1225"] = round(np.mean([r[t]["d1218_1225_pct"] for t in eqs]), 2)
# 225採用銘柄で12/25の下落率順位
px = J[J.date.isin([pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-25")])].pivot(index="ticker", columns="date", values="close").dropna()
ch = (px.iloc[:, 1] / px.iloc[:, 0] - 1) * 100
ch = ch[~ch.index.str.startswith("^")]
ch = ch[ch.index.str.match(r"^\d{4}\.T$")]
out["n225_1225"] = {"n": int(len(ch)), "up": int((ch > 0).sum()), "median_pct": round(float(ch.median()), 2),
                    "rank_from_bottom": {t: int((ch < ch[t]).sum()) + 1 for t in eqs if t in ch}}
# ASML(米国ADR)は12/24半日までで報道後未取引
asml = s("ASML")
out["asml_last"] = {"date": str(asml.index.max().date()), "close": float(asml.iloc[-1])}

# 2. 年末のリバランス: Q4(9/30→12/24)の株と債券の差と、12/24→12/31のS&P500
spx, ief, tlt = s("^GSPC"), s("IEF"), s("TLT")
rows = []
for y in range(2003, 2027):
    a, b = f"{y}-09-30", f"{y}-12-24"
    sp_q = (at(spx, b) / at(spx, a) - 1) * 100
    bd_q = (at(ief, b) / at(ief, a) - 1) * 100
    row = {"year": y, "spx_q4_pct": round(sp_q, 2), "ief_q4_pct": round(bd_q, 2), "gap_pt": round(sp_q - bd_q, 2)}
    if y < 2026:
        row["spx_1224_1231_pct"] = round((at(spx, f"{y}-12-31") / at(spx, b) - 1) * 100, 2)
        row["spx_1224_0115_pct"] = round((at(spx, f"{y+1}-01-15") / at(spx, b) - 1) * 100, 2)
    rows.append(row)
df = pd.DataFrame(rows)
hist = df[df.year < 2026]
lo = hist[hist.gap_pt < 0]
hi = hist[hist.gap_pt >= 0]
out["rebal"] = {
    "rows": rows,
    "this_year": rows[-1],
    "spx_ytd_1224_pct": round((at(spx, "2026-12-24") / at(spx, "2025-12-31") - 1) * 100, 2),
    "ief_ytd_1224_pct": round((at(ief, "2026-12-24") / at(ief, "2025-12-31") - 1) * 100, 2),
    "all": {"n": len(hist), "up": int((hist.spx_1224_1231_pct > 0).sum()),
            "median": round(hist.spx_1224_1231_pct.median(), 2)},
    "stocks_lagged": {"n": len(lo), "up": int((lo.spx_1224_1231_pct > 0).sum()),
                      "median": round(lo.spx_1224_1231_pct.median(), 2), "years": lo.year.tolist(),
                      "median_to_0115": round(lo.spx_1224_0115_pct.median(), 2)},
    "stocks_led": {"n": len(hi), "up": int((hi.spx_1224_1231_pct > 0).sum()),
                   "median": round(hi.spx_1224_1231_pct.median(), 2),
                   "median_to_0115": round(hi.spx_1224_0115_pct.median(), 2)},
    "corr_gap_vs_lastweek": round(float(hist.gap_pt.corr(hist.spx_1224_1231_pct)), 2),
    "top_gap_q": {"n": int((hist.gap_pt >= hist.gap_pt.quantile(2/3)).sum()),
                  "median": round(hist[hist.gap_pt >= hist.gap_pt.quantile(2/3)].spx_1224_1231_pct.median(), 2),
                  "up": int((hist[hist.gap_pt >= hist.gap_pt.quantile(2/3)].spx_1224_1231_pct > 0).sum())},
}
# 月次: 9-11月の各月騰落
out["rebal"]["monthly_2026"] = {m: round((at(spx, e) / at(spx, b0) - 1) * 100, 2) for m, b0, e in
                                [("09", "2026-08-31", "2026-09-30"), ("10", "2026-09-30", "2026-10-31"),
                                 ("11", "2026-10-31", "2026-11-30"), ("12_to24", "2026-11-30", "2026-12-24")]}

# 3. 年末の国債入札・FOMC議事要旨の週: 2年と5年の逆転、年末週の10年金利
dgs2 = fr("DGS2")
fvx = s("^FVX")
tnx = s("^TNX")
both = pd.concat([dgs2.rename("y2"), fvx.rename("y5")], axis=1).dropna()
both = both[both.index >= "2023-01-01"]
both["s"] = (both.y5 - both.y2) * 100
inv = both[both.s < 0]
out["curve"] = {
    "last": {"date": str(both.index.max().date()), "y2": float(both.y2.iloc[-1]), "y5": float(both.y5.iloc[-1]),
             "spread_bp": round(float(both.s.iloc[-1]), 1)},
    "inverted_days_2026": int((inv.index >= "2026-01-01").sum()),
    "first_inv_2026": str(inv[inv.index >= "2026-01-01"].index.min().date()) if len(inv[inv.index >= "2026-01-01"]) else None,
    "last_inv_before_2026": str(inv[inv.index < "2026-01-01"].index.max().date()) if len(inv[inv.index < "2026-01-01"]) else None,
    "dec_2026": {str(k.date()): round(v, 1) for k, v in both.s[both.index >= "2026-12-01"].items()},
    "spread_min_2026": round(float(both.s[both.index >= "2026-01-01"].min()), 1),
}
yr = []
for y in range(2000, 2026):
    a = at(tnx, f"{y}-12-24")
    yr.append({"year": y, "tnx_1224": a,
               "chg_to_1231_bp": round((at(tnx, f"{y}-12-31") - a) * 100, 1),
               "chg_to_0131_bp": round((at(tnx, f"{y+1}-01-31") - a) * 100, 1)})
yd = pd.DataFrame(yr)
hy = yd[yd.tnx_1224 >= 4.0]
out["tnx_yearend"] = {
    "all": {"n": len(yd), "up_to_1231": int((yd.chg_to_1231_bp > 0).sum()), "median_to_1231": round(yd.chg_to_1231_bp.median(), 1),
            "up_to_0131": int((yd.chg_to_0131_bp > 0).sum()), "median_to_0131": round(yd.chg_to_0131_bp.median(), 1)},
    "tnx_ge4": {"n": len(hy), "years": hy.year.tolist(), "up_to_0131": int((hy.chg_to_0131_bp > 0).sum()),
                "median_to_0131": round(hy.chg_to_0131_bp.median(), 1)},
    "last10": {"up_to_0131": int((yd.tail(10).chg_to_0131_bp > 0).sum()), "median_to_0131": round(yd.tail(10).chg_to_0131_bp.median(), 1)},
    "rows": yr,
    "tnx_last": {"date": str(tnx.index.max().date()), "v": float(tnx.iloc[-1])},
    "tnx_ytd_bp": round((float(tnx.iloc[-1]) - at(tnx, "2025-12-31")) * 100, 1),
}
# 10年と日経・ドル円の1月(12/24→1/31)の関係
n225, jpy = s("^N225"), s("JPY=X")
yd["nk"] = [round((at(n225, f"{y+1}-01-31") / at(n225, f"{y}-12-24") - 1) * 100, 2) for y in yd.year]
upy = yd[yd.chg_to_0131_bp > 0]
out["tnx_yearend"]["nikkei_when_yield_up"] = {"n": len(upy), "median": round(upy.nk.median(), 2), "up": int((upy.nk > 0).sum())}
dny = yd[yd.chg_to_0131_bp <= 0]
out["tnx_yearend"]["nikkei_when_yield_down"] = {"n": len(dny), "median": round(dny.nk.median(), 2), "up": int((dny.nk > 0).sum())}

json.dump(out, open("insights/data/analysis/2026-12-28.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ()}, ensure_ascii=False, indent=1, default=float)[:9000])
