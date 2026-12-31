"""Japan & Asia edition 2026-12-31 (Tokyo closed; HK/China/Taiwan/India/ASX/SG/MY open).

Inputs: /tmp/market-data/daily.parquet, daily-review/data/prices_jp.parquet
Output: insights/data/analysis/asia_2026-12-31.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = pd.read_parquet("/tmp/market-data/daily.parquet")
P = D.pivot_table(index="date", columns="ticker", values="close").sort_index()
O = D.pivot_table(index="date", columns="ticker", values="open").sort_index()
JP = pd.read_parquet(ROOT / "daily-review/data/prices_jp.parquet")
JC = JP.pivot_table(index="date", columns="ticker", values="close").sort_index()
JO = JP.pivot_table(index="date", columns="ticker", values="open").sort_index()
ASOF = pd.Timestamp("2026-12-31")
out = {}


def ret_series(t, px=P):
    s = px[t].dropna()
    return s.pct_change().dropna() * 100


def day_stats(t):
    r = ret_series(t)
    last_date = r.index[-1]
    last = r.iloc[-1]
    sd = r.loc[: last_date - pd.Timedelta(days=1)].tail(250).std()
    hist = r.loc[: last_date - pd.Timedelta(days=1)]
    n_ge = int((hist.abs() >= abs(last)).sum())
    return {"date": str(last_date.date()), "ret": round(last, 2), "sigma": round(last / sd, 2),
            "n_abs_ge_since": int(n_ge), "since": str(hist.index[0].date()), "close": round(float(P[t].dropna().iloc[-1]), 4)}


# ---------- 1. Asia day map ----------
idx = {"^HSI": "ハンセン", "000001.SS": "上海総合", "^TWII": "台湾加権", "2330.TW": "TSMC", "^NSEI": "Nifty50",
       "^BSESN": "SENSEX", "^AXJO": "ASX200", "^STI": "STI", "^KLSE": "マレーシア", "HG=F": "銅(COMEX)",
       "CL=F": "WTI", "BZ=F": "ブレント", "SI=F": "銀", "GC=F": "金", "PL=F": "プラチナ", "PA=F": "パラジウム",
       "NKD=F": "CME日経先物", "ES=F": "S&P500先物", "NQ=F": "ナスダック100先物", "JPY=X": "ドル円",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "AUDUSD=X": "豪ドル", "^VIX": "VIX"}
out["day"] = {k: {"name": v, **day_stats(k)} for k, v in idx.items()}

# ---------- 2. Copper: history of big up days + Japanese non-ferrous reaction ----------
hg = ret_series("HG=F")
big = hg[hg >= 8].loc[:"2026-12-30"]
out["copper_big_days_since2000"] = [[str(i.date()), round(v, 2)] for i, v in big.items()]
nonfer = {"5713.T": "住友金属鉱山", "5711.T": "三菱マテリアル", "5706.T": "三井金属", "5714.T": "DOWA",
          "5801.T": "古河電工", "5802.T": "住友電工", "5803.T": "フジクラ", "1623.T": "TOPIX-17鉄鋼・非鉄",
          "8058.T": "三菱商事", "8031.T": "三井物産", "^N225": "日経平均"}
jr = JC.pct_change() * 100
jgap = (JO / JC.shift(1) - 1) * 100
# map each US-dated copper return to the next Tokyo session
tokyo_days = JC.index


def next_tokyo(d):
    nx = tokyo_days[tokyo_days > d]
    return nx[0] if len(nx) else None


# beta of next-day Tokyo returns on copper (US session) over the 3y window
hg3 = hg.loc["2023-09-01":"2026-12-30"]
rows = []
for d, v in hg3.items():
    n = next_tokyo(d)
    if n is None:
        continue
    rows.append({"us": d, "tk": n, "hg": v, **{t: jr.at[n, t] for t in nonfer if t in jr.columns},
                 **{t + "_gap": jgap.at[n, t] for t in nonfer if t in jgap.columns}})
B = pd.DataFrame(rows).dropna(subset=["hg"])
B = B.drop_duplicates("tk", keep="last")
beta = {}
for t, nm in nonfer.items():
    if t not in B:
        continue
    x = B[["hg", t]].dropna()
    b = np.polyfit(x.hg, x[t], 1)[0]
    c = x.hg.corr(x[t])
    beta[nm] = {"beta": round(b, 3), "corr": round(c, 3), "n": len(x)}
out["copper_beta_next_tokyo_3y"] = beta
# analog days in the 3y window (|HG| >= 5%)
an = B[B.hg.abs() >= 5].copy()
an_rows = []
for _, r in an.iterrows():
    row = {"us_date": str(r.us.date()), "tokyo_date": str(r.tk.date()), "hg": round(r.hg, 2)}
    for t, nm in nonfer.items():
        if t in r and pd.notna(r[t]):
            row[nm] = round(r[t], 2)
            # 5-day after
            i = tokyo_days.get_loc(r.tk)
            if i + 4 < len(tokyo_days):
                row[nm + "_5d"] = round((JC[t].iloc[i + 4] / JC[t].iloc[i - 1] - 1) * 100, 2)
    an_rows.append(row)
out["copper_analogs_3y"] = an_rows
# copper ytd and from record
hgs = P["HG=F"].dropna()
out["copper_level"] = {"last": round(hgs.iloc[-1], 4), "ytd": round((hgs.iloc[-1] / hgs.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2),
                       "max_close": round(hgs.loc[:"2026-12-30"].max(), 4), "max_date": str(hgs.loc[:"2026-12-30"].idxmax().date()),
                       "prev_close": round(hgs.iloc[-2], 4)}
# 2025-07-08 and after (tariff episode): HG path
ep = hgs.loc["2025-07-03":"2025-08-05"]
out["copper_2025_episode"] = [[str(i.date()), round(v, 4)] for i, v in ep.items()]
# nonferrous year-to-date & last close
out["nonferrous_last"] = {nm: {"close": round(float(JC[t].dropna().iloc[-1]), 1),
                               "ytd": round((JC[t].dropna().iloc[-1] / JC[t].loc[:"2025-12-30"].dropna().iloc[-1] - 1) * 100, 2),
                               "d1230": round(float(jr[t].dropna().iloc[-1]), 2)} for t, nm in nonfer.items() if t in JC}

# ---------- 3. Oil +5% days -> next Tokyo session ----------
cl = ret_series("CL=F").loc["2023-09-01":"2026-12-30"]
oil_rows = []
for d, v in cl[cl >= 4].items():
    n = next_tokyo(d)
    if n is None:
        continue
    oil_rows.append({"us": str(d.date()), "tk": str(n.date()), "wti": round(v, 2),
                     "n225": round(jr.at[n, "^N225"], 2) if "^N225" in jr else None,
                     "energy_1618": round(jr.at[n, "1618.T"], 2) if "1618.T" in jr else None,
                     "inpex": round(jr.at[n, "1605.T"], 2),
                     "trans_1628": round(jr.at[n, "1628.T"], 2) if "1628.T" in jr else None})
OR = pd.DataFrame(oil_rows)
out["oil_up4_days_3y"] = oil_rows
out["oil_up4_summary"] = {"n": len(OR), "n225_mean": round(OR.n225.mean(), 2), "n225_up": int((OR.n225 > 0).sum()),
                          "inpex_mean": round(OR.inpex.mean(), 2), "inpex_up": int((OR.inpex > 0).sum()),
                          "energy_mean": round(OR.energy_1618.mean(), 2)}
# all days baseline
allr = jr.loc["2023-09-04":, ["^N225", "1605.T"]].dropna()
out["baseline_3y"] = {"n225_mean": round(allr["^N225"].mean(), 3), "inpex_mean": round(allr["1605.T"].mean(), 3)}
# WTI 2026 ytd
cls = P["CL=F"].dropna()
out["wti_ytd"] = round((cls.iloc[-1] / cls.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2)

# ---------- 4. CME Nikkei futures vs last Nikkei close -> next open ----------
nk = P["^N225"].dropna()
nko = O["^N225"].dropna()
fut = P["NKD=F"].dropna()
gap_now = fut.iloc[-1] / nk.iloc[-1] - 1
rows = []
for d in nk.index[nk.index >= "2023-01-01"]:
    i = nk.index.get_loc(d)
    if i + 1 >= len(nk):
        break
    nx = nk.index[i + 1]
    # latest futures close strictly before next Tokyo open date (US session dated before nx)
    f = fut.loc[:nx - pd.Timedelta(days=1)]
    if not len(f) or f.index[-1] < d:
        continue
    g = f.iloc[-1] / nk.iloc[i] - 1
    o = nko.get(nx)
    if o is None or o == 0:
        continue
    rows.append({"d": d, "nx": nx, "gap": g * 100, "open": (o / nk.iloc[i] - 1) * 100,
                 "close": (nk.iloc[i + 1] / nk.iloc[i] - 1) * 100, "hol": (nx - d).days})
G = pd.DataFrame(rows)
b = np.polyfit(G.gap, G.open, 1)
out["nkd_gap"] = {"fut": round(fut.iloc[-1], 1), "nk_close": round(nk.iloc[-1], 2), "gap_pct": round(gap_now * 100, 2),
                  "gap_yen": round(fut.iloc[-1] - nk.iloc[-1], 1),
                  "fit_open_on_gap": {"slope": round(b[0], 3), "intercept": round(b[1], 3), "corr": round(G.gap.corr(G.open), 3), "n": len(G)},
                  "corr_close_on_gap": round(G.gap.corr(G.close), 3),
                  "sign_hit_open": round(((np.sign(G.gap) == np.sign(G.open)) | (G.gap.abs() < 0.05)).mean() * 100, 1),
                  "long_breaks": [{"d": str(r.d.date()), "nx": str(r.nx.date()), "gap": round(r.gap, 2), "open": round(r.open, 2), "close": round(r.close, 2)}
                                  for r in G[G.hol >= 4].itertuples()]}
# daihakkai history (first session of year) open & close vs prior year last close, 2000-
dh = []
for y in range(2001, 2027):
    s = nk.loc[f"{y}-01-01":f"{y}-01-10"]
    prev = nk.loc[:f"{y - 1}-12-31"]
    if not len(s) or not len(prev):
        continue
    d0 = s.index[0]
    o = nko.get(d0)
    dh.append({"y": y, "date": str(d0.date()), "close_ret": round((s.iloc[0] / prev.iloc[-1] - 1) * 100, 2),
               "open_ret": round((o / prev.iloc[-1] - 1) * 100, 2) if o else None})
DH = pd.DataFrame(dh)
out["daihakkai"] = {"rows": dh, "n": len(DH), "up": int((DH.close_ret > 0).sum()), "mean": round(DH.close_ret.mean(), 2),
                    "median": round(DH.close_ret.median(), 2)}

# ---------- 5. 2026 scorecard: local & USD, vs 2025 ----------
mk = {"^TWII": ("台湾加権", "EWT"), "^KS11": ("KOSPI", "EWY"), "^N225": ("日経平均", "EWJ"), "^AXJO": ("ASX200", "EWA"),
      "^KLSE": ("マレーシア", "EWM"), "^STI": ("STI", "EWS"), "^NSEI": ("Nifty50", "INDA"), "000001.SS": ("上海総合", "ASHR"),
      "^HSI": ("ハンセン", "FXI"), "^JKSE": ("インドネシア", "EIDO")}
sc = []
for t, (nm, etf) in mk.items():
    s = P[t].dropna()
    y25 = s.loc[:"2025-12-31"].iloc[-1]
    y24 = s.loc[:"2024-12-31"].iloc[-1]
    e = P[etf].dropna()
    e25 = e.loc[:"2025-12-31"].iloc[-1]
    e24 = e.loc[:"2024-12-31"].iloc[-1]
    h1 = s.loc[:"2026-06-30"].iloc[-1]
    sc.append({"name": nm, "ticker": t, "last_date": str(s.index[-1].date()), "close": round(s.iloc[-1], 2),
               "y2026": round((s.iloc[-1] / y25 - 1) * 100, 2), "y2025": round((y25 / y24 - 1) * 100, 2),
               "h1": round((h1 / y25 - 1) * 100, 2), "h2": round((s.iloc[-1] / h1 - 1) * 100, 2),
               "etf": etf, "etf_last": str(e.index[-1].date()),
               "etf_2026": round((e.iloc[-1] / e25 - 1) * 100, 2), "etf_2025": round((e25 / e24 - 1) * 100, 2)})
SC = pd.DataFrame(sc).sort_values("y2026", ascending=False)
out["scorecard"] = SC.to_dict("records")
out["scorecard_rank_corr_2025_2026_local"] = round(SC.y2025.rank().corr(SC.y2026.rank()), 3)
out["scorecard_rank_corr_2025_2026_usd"] = round(SC.etf_2025.rank().corr(SC.etf_2026.rank()), 3)
acwi = P["ACWI"].dropna()
out["acwi_2026"] = round((acwi.iloc[-1] / acwi.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2)
out["acwi_last"] = str(acwi.index[-1].date())

# ---------- 6. India annual returns history ----------
for t in ["^NSEI", "^BSESN"]:
    s = P[t].dropna()
    ye = s.groupby(s.index.year).last()
    yr = (ye.pct_change() * 100).dropna().round(2)
    out[f"annual_{t}"] = {int(k): float(v) for k, v in yr.items()}
inda = P["INDA"].dropna()
out["inda_2026_to_1230"] = round((inda.iloc[-1] / inda.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2)
inr = P["INR=X"].dropna()
out["inr_2026"] = round((inr.iloc[-1] / inr.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2)
# HSI / Shanghai annual history for "after a 2-up-year"
for t in ["^HSI", "000001.SS", "^TWII"]:
    s = P[t].dropna()
    ye = s.groupby(s.index.year).last()
    out[f"annual_{t}"] = {int(k): float(v) for k, v in (ye.pct_change() * 100).dropna().round(2).items()}

# FX year
for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "IDR=X"]:
    s = P[t].dropna()
    out.setdefault("fx_2026", {})[t] = round((s.iloc[-1] / s.loc[:"2025-12-31"].iloc[-1] - 1) * 100, 2)

Path(ROOT / "insights/data/analysis/asia_2026-12-31.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print(json.dumps(out, ensure_ascii=False, default=str)[:20000])
