"""Japan & Asia edition 2026-12-21 (Mon): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-21 10:17 UTC, manually triggered because the scheduled
data was from 12/19 01:00 UTC) and daily-review/data/prices_jp.parquet (last date 12/18, so 12/21 constituent breadth / sectors are
NOT computed here and are cited from reports in the edition JSON).
Reported values used (cited in the edition): TOPIX 3,909.69 (+65.31) on 12/21 and 3,844.38 on 12/18; SoftBank G + Advantest
contribution ~384 yen, SoftBank G ~235 yen (Zaikei/Fisco).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-21")
PREV = pd.Timestamp("2026-12-18")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-21.json"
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
out["prices_jp_last_date"] = str(pd.to_datetime(jp["date"]).max().date())


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "3350.T": "メタプラネット",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "GC=F": "金先物", "BTC-USD": "ビットコイン"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    if len(r) < 30 or s.index[-1] != ASOF:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    prev = float(s.iloc[-2])
    oo, hh, ll = op[t].get(ASOF, np.nan), hi[t].get(ASOF, np.nan), lo[t].get(ASOF, np.nan)
    snap[t] = dict(name=name, close=r2(s.iloc[-1]), prev_close=r2(prev), prev_date=str(s.index[-2].date()), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   open_pct=r2((oo / prev - 1) * 100), high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap
us = {}
for t in ["^SOX", "NVDA", "MU", "^GSPC", "^NDX"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    us[t] = dict(date=str(s.index[-1].date()), close=r2(s.iloc[-1]), d1=r2(r.iloc[-1]), d3=r2((s.iloc[-1] / s.iloc[-4] - 1) * 100))
out["us_overnight"] = us

# ---------- 1. Catch-up: SOX +8.65% on 12/17 (US), +0.14% on 12/18 (US). Asia 2-day (12/18 + 12/21) cumulative response
#            vs history: for each US day with SOX>=+4%, cumulative Asian return over the next 2 Asian trading days.
sox = px["^SOX"].dropna()
soxr = (sox.pct_change() * 100)
soxr = soxr[soxr.index >= START]
names = {"^N225": "日経平均", "^TWII": "台湾加権", "^KS11": "KOSPI", "^HSI": "ハンセン", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
         "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "285A.T": "キオクシア"}
resp = {}
for t, nm in names.items():
    s = px[t].dropna()
    rows = []
    for d, v in soxr[soxr >= 4].items():
        nxt = s.index[s.index > d]
        if len(nxt) < 2:
            continue
        base = s[s.index <= d]
        if not len(base):
            continue
        b = base.iloc[-1]
        d1 = (s.loc[nxt[0]] / b - 1) * 100
        d2 = (s.loc[nxt[1]] / s.loc[nxt[0]] - 1) * 100
        cum = (s.loc[nxt[1]] / b - 1) * 100
        rows.append((d, nxt[0], nxt[1], v, d1, d2, cum))
    R = pd.DataFrame(rows, columns=["us", "a1", "a2", "sox", "d1", "d2", "cum"])
    today = R[R.a2 == ASOF]
    hist = R[R.a2 < ASOF]
    if not len(today):
        continue
    tr = today.iloc[-1]
    resp[t] = dict(name=nm, n=int(len(hist)), med_d1=r2(hist.d1.median()), med_d2=r2(hist.d2.median()), med_cum=r2(hist.cum.median()),
                   d1=r2(tr.d1), d2=r2(tr.d2), cum=r2(tr.cum), n_cum_le_today=int((hist.cum <= tr.cum).sum()),
                   n_d2_ge_today=int((hist.d2 >= tr.d2).sum()))
out["sox_catchup_2day"] = resp

# ---------- 2. Breadth vs index: N225 vs TOPIX (reported), ex-SBG/Advantest, intraday path of 1306 / 1321
n = px["^N225"].dropna()
chg = float(n.loc[ASOF] - n.loc[PREV])
topix = {"2026-12-18": 3844.38, "2026-12-21": 3909.69}
out["nt"] = dict(n225_chg=r2(chg), n225_pct=r2(chg / n.loc[PREV] * 100),
                 topix_pct=r2((topix["2026-12-21"] / topix["2026-12-18"] - 1) * 100),
                 nt_prev=round(float(n.loc[PREV]) / topix["2026-12-18"], 3), nt_today=round(float(n.loc[ASOF]) / topix["2026-12-21"], 3),
                 two_share=r2(384 / chg * 100), sbg_share=r2(235 / chg * 100), ex_two_pct=r2((chg - 384) / n.loc[PREV] * 100),
                 ex_sbg_pct=r2((chg - 235) / n.loc[PREV] * 100),
                 open_pct=r2((op["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100), high_pct=r2((hi["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100),
                 low_pct=r2((lo["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100), open_share=r2((op["^N225"].loc[ASOF] - n.loc[PREV]) / chg * 100))
# 1321/1306 daily (from daily? not in daily list) -> intraday bars
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp("2026-12-21", tz="UTC")]
    prevday = x[x.index.normalize() == pd.Timestamp("2026-12-18", tz="UTC")]
    pc = float(prevday.close.iloc[-1])
    path = [[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()]
    bars[tk] = dict(prev_last_bar=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100), close_pct=path[-1][1],
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), low_pct=r2((float(day.low.min()) / pc - 1) * 100), path=path)
    # history: days with open gap >= +0.8% -> share of the day's close-to-close move achieved at the open; and after-open drift
    rows = []
    for d, g in x.groupby(x.index.normalize()):
        prv = x[x.index.normalize() < d]
        if not len(prv):
            continue
        pcl = float(prv.close.iloc[-1])
        rows.append((d, (g.open.iloc[0] / pcl - 1) * 100, (g.close.iloc[-1] / pcl - 1) * 100))
    H = pd.DataFrame(rows, columns=["d", "open", "close"]).set_index("d")
    H["drift"] = H.close - H.open
    g = H[(H.open >= 0.8) & (H.index < pd.Timestamp("2026-12-21", tz="UTC"))]
    td = H.loc[pd.Timestamp("2026-12-21", tz="UTC")]
    bars[tk]["hist_gap_up08"] = dict(n=int(len(g)), median_drift=r2(g.drift.median()), n_drift_ge_today=int((g.drift >= td.drift).sum()),
                                     n_drift_pos=int((g.drift > 0).sum()), today_drift=r2(td.drift), first=str(H.index[0].date()))
out["bars"] = bars
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]),
                  gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100))

# ---------- 3. Kioxia vs memory peers today and history of "Kioxia down while Samsung & SKH up >=1.5%"
k = px["285A.T"].dropna()
kr = k.pct_change() * 100
sm = px["005930.KS"].dropna().pct_change() * 100
sk = px["000660.KS"].dropna().pct_change() * 100
M = pd.DataFrame(dict(k=kr, sm=sm, sk=sk)).dropna(subset=["k"]).fillna(0.0)
M = M[M.index >= k.index[1]]
M["spread"] = M.k - (M.sm + M.sk) / 2
td = M.loc[ASOF]
hist = M[M.index < ASOF]
out["kioxia_vs_korea_mem"] = dict(today=dict(kioxia=r2(td.k), samsung=r2(td.sm), skh=r2(td.sk), spread=r2(td.spread)),
                                  n=int(len(hist)), n_spread_le_today=int((hist.spread <= td.spread).sum()), first=str(M.index[0].date()),
                                  n_k_down_both_up15=int(((hist.k < 0) & (hist.sm >= 1.5) & (hist.sk >= 1.5)).sum()))
out["kioxia_bar"] = dict(open=r2(op["285A.T"].loc[ASOF]), high=r2(hi["285A.T"].loc[ASOF]), low=r2(lo["285A.T"].loc[ASOF]),
                         close=r2(k.loc[ASOF]), prev=r2(k.loc[PREV]),
                         open_pct=r2((op["285A.T"].loc[ASOF] / k.loc[PREV] - 1) * 100), high_pct=r2((hi["285A.T"].loc[ASOF] / k.loc[PREV] - 1) * 100),
                         low_pct=r2((lo["285A.T"].loc[ASOF] / k.loc[PREV] - 1) * 100),
                         from_high_pct=r2((k.loc[ASOF] / hi["285A.T"].loc[ASOF] - 1) * 100),
                         d21=r2((k.iloc[-1] / k.iloc[-22] - 1) * 100), max_close=r2(k.max()), max_date=str(k.idxmax().date()),
                         from_max=r2((k.iloc[-1] / k.max() - 1) * 100))
for t in ["8035.T", "6857.T", "4062.T"]:
    out.setdefault("jp_semis_today", {})[t] = dict(open_pct=r2((op[t].loc[ASOF] / px[t].loc[PREV] - 1) * 100),
                                                    high_pct=r2((hi[t].loc[ASOF] / px[t].loc[PREV] - 1) * 100),
                                                    close_pct=r2((px[t].loc[ASOF] / px[t].loc[PREV] - 1) * 100))

# ---------- 4. North Asia vs India/ASEAN split. Today: TW & KR >= +2.5%, Nifty < 0, KLCI < 0. Look at history since 2010.
A = pd.DataFrame({k_: px[k_].dropna().pct_change() * 100 for k_ in ["^TWII", "^KS11", "^N225", "^NSEI", "^KLSE", "^JKSE", "^STI", "^HSI"]})
A = A[A.index >= "2010-01-01"].dropna(subset=["^TWII", "^KS11", "^NSEI"])
A["north"] = A[["^TWII", "^KS11"]].mean(axis=1)
A["gap_ni"] = A.north - A["^NSEI"]
ta = A.loc[ASOF]
ha = A[A.index < ASOF]
cond = ha[(ha["^TWII"] >= 2.5) & (ha["^KS11"] >= 2.5) & (ha["^NSEI"] < 0)]
fwd = []
tw = px["^TWII"].dropna()
ni = px["^NSEI"].dropna()
for d in cond.index:
    def f(s, k_):
        i = s.index.searchsorted(d)
        if i + k_ >= len(s):
            return np.nan
        return (s.iloc[i + k_] / s.iloc[i] - 1) * 100
    fwd.append([str(d.date()), r2(cond.loc[d, "^TWII"]), r2(cond.loc[d, "^KS11"]), r2(cond.loc[d, "^NSEI"]), r2(f(tw, 5)), r2(f(ni, 5)), r2(f(tw, 20)), r2(f(ni, 20))])
F = pd.DataFrame(fwd, columns=["d", "tw", "kr", "ni", "tw5", "ni5", "tw20", "ni20"])
out["north_vs_india"] = dict(today=dict(tw=r2(ta["^TWII"]), kr=r2(ta["^KS11"]), ni=r2(ta["^NSEI"]), klci=r2(ta["^KLSE"]), jkse=r2(ta["^JKSE"]),
                                        sti=r2(ta["^STI"]), gap=r2(ta.gap_ni)),
                             n_hist=int(len(ha)), n_gap_ge_today=int((ha.gap_ni >= ta.gap_ni).sum()), first=str(ha.index[0].date()),
                             n_cond=int(len(cond)), cond_rows=fwd[-12:],
                             med_tw5=r2(F.tw5.median()), med_ni5=r2(F.ni5.median()), med_tw20=r2(F.tw20.median()), med_ni20=r2(F.ni20.median()),
                             n_tw20_gt_ni20=int((F.tw20 > F.ni20).sum()), n_fwd20=int(F.tw20.notna().sum()))
rel = {}
for t in ["^N225", "^TWII", "^KS11", "^HSI", "^STI", "^JKSE", "^KLSE", "^NSEI", "^AXJO"]:
    s = px[t].dropna()
    rel[t] = dict(d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                  ytd=r2((s.iloc[-1] / s[s.index < "2026-01-01"].iloc[-1] - 1) * 100),
                  from_52w_high=r2((s.iloc[-1] / s.iloc[-250:].max() - 1) * 100))
out["asia_rel"] = rel

# ---------- 5. Risk-on mix in Japan: growth ETF vs TOPIX (reported), REIT, high dividend, bond ETF
topix_pct = out["nt"]["topix_pct"]
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "1570.T"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]), vs_topix=r2(r.loc[ASOF] - topix_pct), sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()),
                  vol=int(daily[(daily.ticker == t) & (daily.date == ASOF)].volume.iloc[0]),
                  vol_med20=int(daily[(daily.ticker == t)].set_index("date").volume.iloc[-21:-1].median()))
out["risk_mix"] = mix
# growth minus REIT spread history (2516 - 1343)
g = (px["2516.T"].dropna().pct_change() * 100 - px["1343.T"].dropna().pct_change() * 100).dropna()
g = g[g.index >= START]
out["growth_minus_reit"] = dict(today=r2(g.loc[ASOF]), n=int(len(g) - 1), n_ge_today=int((g.iloc[:-1] >= g.loc[ASOF]).sum()))
# 2510 recent rows for data check
b = daily[(daily.ticker == "2510.T") & (daily.date >= "2026-12-10")][["date", "close", "volume"]]
out["bond_etf_recent"] = [[str(d.date()), r2(c), int(v)] for d, c, v in b.values]

# ---------- 6. SoftBank G: 5-day run and margin cost
s = px["9984.T"].dropna()
r5 = (s / s.shift(5) - 1) * 100
r5h = r5[(r5.index >= START) & (r5.index < ASOF)].dropna()
out["sbg"] = dict(d1=r2((s.loc[ASOF] / s.loc[PREV] - 1) * 100), d5=r2(r5.loc[ASOF]), n5=int(len(r5h)),
                  n5_ge_today=int((r5h >= r5.loc[ASOF]).sum()), close=r2(s.loc[ASOF]),
                  high_today=r2(hi["9984.T"].loc[ASOF]), max_close=r2(s.max()), max_date=str(s.idxmax().date()),
                  from_max=r2((s.iloc[-1] / s.max() - 1) * 100),
                  max_since_2025=r2(s[s.index >= "2025-01-01"].max()), close_1215=r2(s.loc["2026-12-15"]))
# past 5d >= +25% episodes and next 5d / 10d
ep = []
last = None
for d, v in r5h[r5h >= 25].items():
    if last is not None and (d - last).days < 10:
        continue
    last = d
    i = s.index.get_loc(d)
    ep.append([str(d.date()), r2(v), r2((s.iloc[i + 5] / s.iloc[i] - 1) * 100) if i + 5 < len(s) else None,
               r2((s.iloc[i + 10] / s.iloc[i] - 1) * 100) if i + 10 < len(s) else None])
out["sbg_5d_ge25_episodes"] = ep

# ---------- 7. Margin: stock-level 12/18 application day (N225 +1.20%)
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())
nr = n.pct_change() * 100
mh = []
for i in range(max(1, len(dates) - 8), len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    tx, ty = float(x.sum()), float(ms[ms.date == dates[i - 1]]["buy_shs"].sum())
    vx = float(ms[ms.date == dates[i]]["buy_val"].sum())
    vy = float(ms[ms.date == dates[i - 1]]["buy_val"].sum())
    mh.append([str(pd.Timestamp(dates[i]).date()), int((x > y).sum()), int((x < y).sum()), r2((tx / ty - 1) * 100), r2((vx / vy - 1) * 100),
               r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"],
                      r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
out["margin_top_agg"] = mr["top_agg"]
# Kioxia: buy shares path last 10 application days vs price
kx = ms[ms.code.astype(str).str.startswith("285A")].sort_values("date").tail(10)
out["kioxia_margin_path"] = [[str(d.date()), int(bs), r2(px["285A.T"].get(d))] for d, bs in kx[["date", "buy_shs"]].values]
sx = ms[ms.code.astype(str).str.startswith("9984")].sort_values("date").tail(10)
out["sbg_margin_path"] = [[str(d.date()), int(bs), r2(px["9984.T"].get(d))] for d, bs in sx[["date", "buy_shs"]].values]

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k_: v for k_, v in out.items() if k_ not in ("snapshot",)}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
