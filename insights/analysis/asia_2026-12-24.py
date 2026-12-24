"""Japan & Asia edition 2026-12-24 (Thu, Christmas Eve): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-24 10:12 UTC, manually triggered because the scheduled data was
from 01:54 UTC). daily-review/data/prices_jp.parquet ends 12/23, so today's constituent breadth is the reported value (Fisco: 185 up /
38 down / 2 unch among Nikkei 225 constituents; Prime 1,281 up / 232 down, Kabutan). TOPIX: reported 3,899.59 -> 3,925.33.
Indonesia (^JKSE) has no 12/24 row (holiday). SOX/S&P500 are the 12/23 US closes.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-24")
PREV = pd.Timestamp("2026-12-23")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-24.json"
TOPIX = {"2026-12-22": 3921.51, "2026-12-23": 3899.59, "2026-12-24": 3925.33}
out = {}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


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
jpx = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jp["date"].max().date())

idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^KLSE": "KLCI", "^SET.BK": "SET", "^AXJO": "ASX200", "^NSEI": "Nifty50", "^BSESN": "SENSEX",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン", "9984.T": "ソフトバンクG",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット", "2558.T": "S&P500ETF(東証)",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "JPY=X": "ドル円", "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "GC=F": "金先物",
       "BZ=F": "ブレント原油", "CL=F": "WTI原油", "HG=F": "銅", "BTC-USD": "ビットコイン"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30 or s.index[-1] != ASOF or s.index[-2] != PREV:
        snap[t] = dict(name=name, note="no 12/23-12/24 pair", last=str(s.index[-1].date()))
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, close=r2(s.iloc[-1]), prev_close=r2(s.iloc[-2]), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), d3=r2((s.iloc[-1] / s.iloc[-4] - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
    if t in op and not np.isnan(op[t].get(ASOF, np.nan)):
        snap[t].update(open_pct=r2((op[t].loc[ASOF] / s.iloc[-2] - 1) * 100), high_pct=r2((hi[t].loc[ASOF] / s.iloc[-2] - 1) * 100),
                       low_pct=r2((lo[t].loc[ASOF] / s.iloc[-2] - 1) * 100), open_to_close=r2((s.iloc[-1] / op[t].loc[ASOF] - 1) * 100))
out["snapshot"] = snap
us = {}
for t in ["^SOX", "^GSPC", "^NDX", "^VIX"]:
    s = px[t].dropna()
    us[t] = dict(date=str(s.index[-1].date()), close=r2(s.iloc[-1]), d1=r2(s.pct_change().iloc[-1] * 100))
out["us_overnight"] = us

# ---------- 1. Did the US-China truce extension add anything beyond the overnight US move? (SOX and S&P500 regressions)
sox = px["^SOX"].dropna(); soxr = sox.pct_change() * 100
spx = px["^GSPC"].dropna(); spxr = spx.pct_change() * 100
names = {"^N225": "日経平均", "^TWII": "台湾加権", "^KS11": "KOSPI", "^HSI": "ハンセン", "000001.SS": "上海総合", "^NSEI": "Nifty50",
         "2330.TW": "TSMC", "000660.KS": "SKハイニックス", "005930.KS": "サムスン電子", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト",
         "4062.T": "イビデン", "285A.T": "キオクシア", "9984.T": "ソフトバンクG"}
resid = {}
for t, nm in names.items():
    s = px[t].dropna()
    r = s.pct_change() * 100
    R = pd.DataFrame(dict(r=r))
    R = R[R.index >= START]
    # previous US session for each Asian date
    R["sox"] = [soxr[soxr.index < d].iloc[-1] if (soxr.index < d).any() else np.nan for d in R.index]
    R["spx"] = [spxr[spxr.index < d].iloc[-1] if (spxr.index < d).any() else np.nan for d in R.index]
    R = R.dropna()
    H = R[R.index < ASOF]
    td = R.loc[ASOF]
    res_d = {}
    for f in ["sox", "spx"]:
        b = np.polyfit(H[f], H.r, 1)
        hr = H.r - (b[0] * H[f] + b[1])
        exp = b[0] * td[f] + b[1]
        rs = td.r - exp
        res_d[f] = dict(beta=r2(b[0]), expected=r2(exp), resid=r2(rs), resid_sigma=r2(rs / float(hr.iloc[-250:].std())),
                        n_resid_le_today=int((hr <= rs).sum()))
    # SOX rebound day after SOX <= -4%: how did this name do on the 2-day basis?
    resid[t] = dict(name=nm, d1=r2(td.r), sox_prev=r2(td.sox), spx_prev=r2(td.spx), n=int(len(H)), sox_fit=res_d["sox"], spx_fit=res_d["spx"])
out["resid"] = resid

# ---------- 2. Gap-up then fade: Nikkei / KOSPI / Taiex open vs close
fade = {}
for t in ["^N225", "^KS11", "^TWII"]:
    s = px[t].dropna(); o = op[t].reindex(s.index); h = hi[t].reindex(s.index)
    F = pd.DataFrame(dict(c=s, o=o, h=h, pc=s.shift(1))).dropna()
    F = F[F.index >= "2010-01-01"]
    F = F[(F.o != F.c) | (F.o != F.h)]  # drop rows where OHLC are flat placeholders
    F["gap"] = (F.o / F.pc - 1) * 100
    F["oc"] = (F.c / F.o - 1) * 100
    F["hc"] = (F.c / F.h - 1) * 100
    F["cc"] = (F.c / F.pc - 1) * 100
    F["next"] = F.cc.shift(-1)
    td = F.loc[ASOF]
    H = F[F.index < ASOF]
    sel = H[H.gap >= td.gap * 0.8]
    fade[t] = dict(gap=r2(td.gap), oc=r2(td.oc), hc=r2(td.hc), cc=r2(td.cc), n_hist=int(len(H)), first=str(H.index[0].date()),
                   n_gap_ge=int(len(sel)), gap_threshold=r2(td.gap * 0.8), n_gap_ge_oc_neg=int((sel.oc < 0).sum()),
                   med_oc_when_gap=r2(sel.oc.median()), n_oc_le_today=int((sel.oc <= td.oc).sum()),
                   med_next_when_gap_fade=r2(sel[sel.oc < 0].next.median()), n_next_pos_when_gap_fade=int((sel[sel.oc < 0].next > 0).sum()),
                   n_gap_fade=int((sel.oc < 0).sum()))
out["fade"] = fade
# 60-minute bars for 1306/1321 (TOPIX / Nikkei ETF), path vs previous last bar
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    prevday = x[x.index.normalize() == pd.Timestamp(PREV.date(), tz="UTC")]
    pc = float(prevday.close.iloc[-1])
    bars[tk] = dict(prev_last_bar=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), high_bar=(day.high.idxmax() + pd.Timedelta(hours=9)).strftime("%H:%M"),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    vol_by_bar=[int(v) for v in day.volume], vol_day=int(day.volume.sum()))
    dv = x.groupby(x.index.normalize()).volume.sum()
    dv = dv[dv.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["vol_med20"] = int(dv.iloc[-20:].median())
    bars[tk]["vol_rank_in_hist"] = int((dv <= bars[tk]["vol_day"]).sum()); bars[tk]["vol_hist_n"] = int(len(dv))
    bars[tk]["vol_hist_first"] = str(dv.index[0].date())
out["bars"] = bars
nkd = px["NKD=F"].dropna(); n = px["^N225"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]), gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100))

# ---------- 3. Breadth: 185/225 up (82%) with the Nikkei only +0.70%. History from prices_jp (constituents), through 12/23
cons = [c for c in jpx.columns if c.endswith(".T") and not c.startswith(("1", "2"))]
cr = jpx[cons].pct_change() * 100
cnt = cr.notna().sum(axis=1)
upshare = (cr > 0).sum(axis=1) / cnt * 100
ew = cr.mean(axis=1)
nr = n.pct_change() * 100
B = pd.DataFrame(dict(up=upshare, ew=ew, n=nr, cnt=cnt)).dropna()
B = B[(B.cnt >= 200)]
B["n_next"] = B.n.shift(-1)
today_up = 185 / 223 * 100  # excluding 2 unchanged from the denominator? use 185/225 for comparability with (r>0)/count
today_up_all = 185 / 225 * 100
out["breadth"] = dict(today_up_pct=r2(today_up_all), today_n=r2(nr.loc[ASOF]),
                      yday_up_pct=r2(B.loc[PREV, "up"]), yday_ew=r2(B.loc[PREV, "ew"]), yday_n=r2(B.loc[PREV, "n"]),
                      n_hist=int(len(B)), first=str(B.index[0].date()),
                      n_up_ge_today=int((B.up >= today_up_all).sum()),
                      n_up_ge_today_and_n_le_today=int(((B.up >= today_up_all) & (B.n <= nr.loc[ASOF])).sum()),
                      dates_up_ge_and_n_le=[str(d.date()) for d in B[(B.up >= today_up_all) & (B.n <= nr.loc[ASOF])].index],
                      med_n_when_up_ge=r2(B[B.up >= today_up_all].n.median()))
# pair pattern: day1 Nikkei <= -1% with up-share <= 40%, next day up-share >= 80%
pairs = []
idxs = list(B.index)
for i in range(1, len(idxs)):
    d0, d1 = idxs[i - 1], idxs[i]
    if B.loc[d0, "n"] <= -1 and B.loc[d0, "up"] <= 40 and B.loc[d1, "up"] >= 80:
        pairs.append([str(d0.date()), r2(B.loc[d0, "n"]), r2(B.loc[d0, "up"]), str(d1.date()), r2(B.loc[d1, "n"]), r2(B.loc[d1, "up"])])
out["breadth"]["pairs_down_narrow_then_broad"] = pairs
# NT ratio
out["nt"] = dict(nt_prev=round(float(n.loc[PREV]) / TOPIX["2026-12-23"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-24"], 3),
                 topix_pct=r2((TOPIX["2026-12-24"] / TOPIX["2026-12-23"] - 1) * 100), n225_pct=r2(nr.loc[ASOF]),
                 n225_chg=r2(n.loc[ASOF] - n.loc[PREV]),
                 top2_share=r2(132 / (n.loc[ASOF] - n.loc[PREV]) * 100),
                 ex_top2_pct=r2((n.loc[ASOF] - n.loc[PREV] - 132) / n.loc[PREV] * 100))
# risk mix ETFs
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "2558.T", "3350.T"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    if s.index[-1] == ASOF and s.index[-2] == PREV:
        mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]), vs_topix=r2(r.loc[ASOF] - out["nt"]["topix_pct"]), sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()))
out["risk_mix"] = mix

# ---------- 4. India diverged: Nifty down while Japan/Korea/Taiwan/HK were up
cols = ["^N225", "^KS11", "^TWII", "^HSI", "^NSEI"]
A = pd.DataFrame({k: px[k].dropna().pct_change() * 100 for k in cols}).dropna()
A = A[A.index >= "2010-01-01"]
td = A.loc[ASOF]
H = A[A.index < ASOF]
cond = (H["^NSEI"] <= td["^NSEI"]) & (H[["^N225", "^KS11", "^TWII", "^HSI"]] > 0).all(axis=1)
inr = px["INR=X"].dropna(); inrr = inr.pct_change() * 100
out["india"] = dict(nifty=r2(td["^NSEI"]), sigma=snap["^NSEI"].get("sigma"), n_hist=int(len(H)), first=str(H.index[0].date()),
                    n_combo=int(cond.sum()), dates_combo=[str(d.date()) for d in H[cond].index][-12:],
                    n_nifty_le=int((H["^NSEI"] <= td["^NSEI"]).sum()),
                    nifty_minus_asia=r2(td["^NSEI"] - td[["^N225", "^KS11", "^TWII", "^HSI"]].mean()),
                    corr_250_nifty_n225=r2(H["^NSEI"].iloc[-250:].corr(H["^N225"].iloc[-250:])),
                    inr_last=round(float(inr.iloc[-1]), 3), inr_d1=r2(inrr.iloc[-1]), inr_d21=r2((inr.iloc[-1] / inr.iloc[-22] - 1) * 100),
                    inr_max_since_2003=round(float(inr.max()), 3), inr_max_date=str(inr.idxmax().date()),
                    nifty_d21=snap["^NSEI"].get("d21"), nifty_from_60d_high=r2((px["^NSEI"].dropna().iloc[-1] / px["^NSEI"].dropna().iloc[-60:].max() - 1) * 100))
# Nifty relative to MSCI Asia ex: 1-month and 3-month vs Nikkei/Taiex/KOSPI
rel = {}
for t in ["^NSEI", "^N225", "^KS11", "^TWII", "^HSI"]:
    s = px[t].dropna()
    rel[t] = dict(m1=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100), m3=r2((s.iloc[-1] / s.iloc[-64] - 1) * 100))
out["india"]["rel"] = rel

# ---------- 5. Year-end: Nikkei from the Dec 24 session (or last session on/before Dec 24) to the year's last session
ye = []
for y in range(2000, 2026):
    s = n[(n.index.year == y)]
    a = s[s.index <= pd.Timestamp(f"{y}-12-24")]
    if not len(a) or s.index[-1] <= a.index[-1]:
        continue
    d0 = a.index[-1]
    e = s.iloc[-1]
    # next calendar year first 5 sessions
    nx = n[n.index.year == y + 1]
    f5 = (nx.iloc[4] / e - 1) * 100 if len(nx) > 4 else np.nan
    ye.append([y, str(d0.date()), str(s.index[-1].date()), r2((e / a.iloc[-1] - 1) * 100), r2(f5)])
Y = pd.DataFrame(ye, columns=["y", "d0", "d1", "to_ye", "next5"])
last10 = Y[Y.y >= 2016]
out["year_end"] = dict(rows=ye, n=len(Y), n_pos=int((Y.to_ye > 0).sum()), median=r2(Y.to_ye.median()), mean=r2(Y.to_ye.mean()),
                       n_last10=len(last10), n_pos_last10=int((last10.to_ye > 0).sum()), med_last10=r2(last10.to_ye.median()),
                       min=r2(Y.to_ye.min()), min_year=int(Y.loc[Y.to_ye.idxmin(), "y"]), max=r2(Y.to_ye.max()), max_year=int(Y.loc[Y.to_ye.idxmax(), "y"]),
                       next5_median=r2(Y.next5.median()), n_next5_pos=int((Y.next5 > 0).sum()), n_next5=int(Y.next5.notna().sum()))
# where does 2026 YTD stand
s26 = n[n.index.year == 2026]
n25 = n[n.index.year == 2025].iloc[-1]
out["year_end"]["ytd_2026"] = r2((n.loc[ASOF] / n25 - 1) * 100)
out["year_end"]["high_2026"] = r2(s26.max()); out["year_end"]["high_2026_date"] = str(s26.idxmax().date())
out["year_end"]["from_high"] = r2((n.loc[ASOF] / s26.max() - 1) * 100)

# ---------- 6. FX
fx = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "INR=X", "IDR=X"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    fx[t] = dict(date=str(s.index[-1].date()), last=round(float(s.iloc[-1]), 4), d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()),
                 d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                 max_252=round(float(s.iloc[-252:].max()), 4), max_252_date=str(s.iloc[-252:].idxmax().date()))
jpy = px["JPY=X"].dropna()
jr = jpy.pct_change() * 100
out["fx"] = fx
out["fx"]["jpy_abs_5d_sum"] = r2(jr.iloc[-5:].abs().sum())
out["fx"]["jpy_range_10d"] = [r2(jpy.iloc[-10:].min()), r2(jpy.iloc[-10:].max())]
out["fx"]["jpy_max_since_2000"] = r2(jpy.max()); out["fx"]["jpy_max_date"] = str(jpy.idxmax().date())
# oil
oil = {}
for t in ["BZ=F", "CL=F"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    oil[t] = dict(dates=[str(d.date()) for d in s.index[-4:]], closes=[r2(v) for v in s.iloc[-4:]], d1=r2(r.iloc[-1]),
                  d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["oil"] = oil
hs = px["^HSI"].dropna(); hr_ = hs.pct_change() * 100
streak = 0
for v in hr_.iloc[::-1]:
    if v > 0:
        streak += 1
    else:
        break
out["hsi"] = dict(streak=streak, d5=snap["^HSI"]["d5"], wk=r2((hs.iloc[-1] / hs[hs.index <= pd.Timestamp("2026-12-18")].iloc[-1] - 1) * 100))

# ---------- 7. Margin: Advantest dip-buying again on 12/23 (stock-level, application-date basis)
mr = json.load(open(D + "margin_report.json"))
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())
mh = []
for i in range(max(1, len(dates) - 8), len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    yv = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    tx, ty = float(x.sum()), float(ms[ms.date == dates[i - 1]]["buy_shs"].sum())
    vx = float(ms[ms.date == dates[i]]["buy_val"].sum()); vy = float(ms[ms.date == dates[i - 1]]["buy_val"].sum())
    mh.append([str(pd.Timestamp(dates[i]).date()), int((x > yv).sum()), int((x < yv).sum()), r2((tx / ty - 1) * 100), r2((vx / vy - 1) * 100),
               r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"],
                      r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
out["margin_top_agg"] = mr["top_agg"]
paths = {}
for code, t in [("6857", "6857.T"), ("8035", "8035.T"), ("285A", "285A.T"), ("4062", "4062.T")]:
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").tail(10)
    paths[t] = [[str(d.date()), int(bs), int(ss), r2(px[t].get(d)), r2(px[t].pct_change().get(d) * 100 if d in px[t].index else None)]
                for d, bs, ss in kx[["date", "buy_shs", "sell_shs"]].values]
out["margin_paths"] = paths
adv = ms[ms.code.astype(str).str.startswith("6857")].sort_values("date").set_index("date")
ach = adv.buy_shs.pct_change() * 100
out["adv_buy"] = dict(hist_days=int(ach.notna().sum()), n_ge_9=int((ach >= 9).sum()), dates_ge_9=[str(d.date()) for d in ach[ach >= 9].index],
                      chg_2d=r2((adv.buy_shs.iloc[-1] / adv.buy_shs.iloc[-3] - 1) * 100),
                      ratio_now=r2(adv.buy_shs.iloc[-1] / adv.sell_shs.iloc[-1]), ratio_3d_ago=r2(adv.buy_shs.iloc[-3] / adv.sell_shs.iloc[-3]))
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "snapshot"}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
