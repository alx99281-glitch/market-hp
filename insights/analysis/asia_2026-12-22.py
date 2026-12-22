"""Japan & Asia edition 2026-12-22 (Tue): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-22 10:11 UTC, manually triggered because the scheduled
data was from 02:52 UTC) and daily-review/data/prices_jp.parquet (last date 12/21; today's constituent breadth is NOT computed and is
cited from reports). TOPIX daily history uses the TOPIX ETF 1306.T from prices_jp as a proxy; today's TOPIX change is the reported
value 3,909.69 -> 3,921.51 (+0.30%).
Reported values used: Advantest + Tokyo Electron pushed the Nikkei down ~374 yen, Advantest ~235 yen; top-5 negative contributors ~519 yen;
Toyota top positive ~22 yen (Fisco / Kabutan via search).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-22")
PREV = pd.Timestamp("2026-12-21")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-22.json"
TOPIX = {"2026-12-21": 3909.69, "2026-12-22": 3921.51}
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
jp["date"] = pd.to_datetime(jp["date"])
jpx = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jp["date"].max().date())


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "JPY=X": "ドル円", "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "GC=F": "金先物"}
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
    snap[t] = dict(name=name, close=r2(s.iloc[-1]), prev_close=r2(prev), prev_date=str(s.index[-2].date()), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   open_pct=r2((op[t].get(ASOF) / prev - 1) * 100), high_pct=r2((hi[t].get(ASOF) / prev - 1) * 100),
                   low_pct=r2((lo[t].get(ASOF) / prev - 1) * 100),
                   d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), d3=r2((s.iloc[-1] / s.iloc[-4] - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap
us = {}
for t in ["^SOX", "NVDA", "MU", "^GSPC", "^NDX", "ASML", "AMAT", "LRCX"]:
    if t not in px:
        continue
    s = px[t].dropna()
    us[t] = dict(date=str(s.index[-1].date()), close=r2(s.iloc[-1]), d1=r2(s.pct_change().iloc[-1] * 100))
out["us_overnight"] = us

# ---------- 1. Nikkei down / TOPIX up. History with N225 vs 1306.T (TOPIX ETF) daily since 2023-09.
n = px["^N225"].dropna()
nr = n.pct_change() * 100
tp = jpx["1306.T"].dropna()
tr = tp.pct_change() * 100
topix_today = (TOPIX["2026-12-22"] / TOPIX["2026-12-21"] - 1) * 100
S = pd.DataFrame(dict(n=nr, t=tr)).dropna()
S = S[S.index >= START]
S["spr"] = S.n - S.t
# 1306.T has a price-unit break on 2026-04-01 (+948% in one day): drop that day and the 6 trading days before it (5-day forward windows)
brk = S.index.get_loc(pd.Timestamp("2026-04-01"))
S = S.drop(S.index[max(0, brk - 6):brk + 1])
out["nt_proxy_note"] = "1306.T price break on 2026-04-01 excluded with prior 6 days"
spr_today = float(nr.loc[ASOF] - topix_today)
cond = S[(S.n < 0) & (S.t > 0)]
big = S[S.spr <= spr_today]
nfw = []
for d in big.index:
    i = n.index.get_loc(d)
    f5 = (n.iloc[i + 5] / n.iloc[i] - 1) * 100 if i + 5 < len(n) else np.nan
    t5 = (tp.iloc[tp.index.get_loc(d) + 5] / tp.loc[d] - 1) * 100 if tp.index.get_loc(d) + 5 < len(tp) else np.nan
    nfw.append([str(d.date()), r2(S.loc[d, "n"]), r2(S.loc[d, "t"]), r2(S.loc[d, "spr"]), r2(f5), r2(t5)])
F = pd.DataFrame(nfw, columns=["d", "n", "t", "spr", "n5", "t5"])
chg = float(n.loc[ASOF] - n.loc[PREV])
out["nt"] = dict(n225_chg=r2(chg), n225_pct=r2(nr.loc[ASOF]), topix_pct=r2(topix_today), spread=r2(spr_today),
                 nt_prev=round(float(n.loc[PREV]) / TOPIX["2026-12-21"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-22"], 3),
                 n_hist=int(len(S)), n_n_down_t_up=int(len(cond)), n_spread_le_today=int(len(big)), first=str(S.index[0].date()),
                 big_rows=nfw, med_n5=r2(F.n5.median()), med_t5=r2(F.t5.median()), n_t5_gt_n5=int((F.t5 > F.n5).sum()), n_fwd=int(F.n5.notna().sum()),
                 two_share=r2(374 / -chg * 100), adv_share=r2(235 / -chg * 100), ex_two_pct=r2((chg + 374) / n.loc[PREV] * 100),
                 ex_top5_yen=r2(chg + 519), ex_top5_pct=r2((chg + 519) / n.loc[PREV] * 100))
cond_big = big[(big.n < 0) & (big.t > 0)]
out["nt"]["n_cond_big"] = int(len(cond_big))
out["nt"]["cond_big_dates"] = [str(d.date()) for d in cond_big.index]
FC = F[F.d.isin(out["nt"]["cond_big_dates"])]
out["nt"]["cond_big_med_n5"] = r2(FC.n5.median())
out["nt"]["cond_big_med_t5"] = r2(FC.t5.median())
out["nt"]["cond_big_n_n5_pos"] = int((FC.n5 > 0).sum())
out["nt"]["cond_big_n_n5_gt_t5"] = int((FC.n5 > FC.t5).sum())
# NT ratio level history (proxy is not the same scale; use reported TOPIX for today/yesterday only)
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]),
                  gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100))

# ---------- 2. Asia chip drop vs overnight SOX: residual vs beta to previous US SOX day.
sox = px["^SOX"].dropna()
soxr = sox.pct_change() * 100
names = {"2330.TW": "TSMC", "000660.KS": "SKハイニックス", "005930.KS": "サムスン電子", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト",
         "4062.T": "イビデン", "285A.T": "キオクシア", "^TWII": "台湾加権", "^KS11": "KOSPI", "^N225": "日経平均"}
resid = {}
for t, nm in names.items():
    s = px[t].dropna()
    r = s.pct_change() * 100
    rows = []
    for d, v in r.items():
        if d < pd.Timestamp(START):
            continue
        prior = soxr[soxr.index < d].dropna()
        if not len(prior):
            continue
        rows.append((d, v, prior.iloc[-1]))
    R = pd.DataFrame(rows, columns=["d", "r", "sox"]).set_index("d").dropna()
    H = R[R.index < ASOF]
    b = np.polyfit(H.sox, H.r, 1)
    H_res = H.r - (b[0] * H.sox + b[1])
    td = R.loc[ASOF]
    res = td.r - (b[0] * td.sox + b[1])
    sd = float(H_res.iloc[-250:].std())
    resid[t] = dict(name=nm, d1=r2(td.r), sox_prev=r2(td.sox), beta=r2(b[0]), expected=r2(b[0] * td.sox + b[1]), resid=r2(res),
                    resid_sigma=r2(res / sd), n=int(len(H)), n_resid_le_today=int((H_res <= res).sum()), first=str(H.index[0].date()))
out["chip_resid"] = resid
# Kioxia vs Korea memory today & 2 days
k2 = {}
for t in ["285A.T", "000660.KS", "005930.KS", "8035.T", "6857.T", "2330.TW"]:
    s = px[t].dropna()
    k2[t] = dict(d1=r2((s.loc[ASOF] / s.loc[PREV] - 1) * 100), d2=r2((s.loc[ASOF] / s.iloc[-3] - 1) * 100),
                 d3=r2((s.loc[ASOF] / s.iloc[-4] - 1) * 100), base3=str(s.index[-4].date()))
out["chip_multi_day"] = k2

# ---------- 3. Yesterday's North-Asia rally reversed. TW & KR >= +2.5% then next day both <= -2%.
A = pd.DataFrame({k_: px[k_].dropna().pct_change() * 100 for k_ in ["^TWII", "^KS11", "^N225", "^NSEI", "^KLSE", "^JKSE", "^STI", "^HSI", "^AXJO", "^SET.BK"]})
A = A[A.index >= "2010-01-01"]
B = A.dropna(subset=["^TWII", "^KS11"])
up = B[(B["^TWII"] >= 2.5) & (B["^KS11"] >= 2.5)]
rev = []
for d in up.index:
    i = B.index.get_loc(d)
    if i + 1 >= len(B):
        continue
    nx = B.iloc[i + 1]
    rev.append([str(d.date()), str(B.index[i + 1].date()), r2(B.loc[d, "^TWII"]), r2(B.loc[d, "^KS11"]), r2(nx["^TWII"]), r2(nx["^KS11"])])
RV = pd.DataFrame(rev, columns=["d", "nx", "tw", "kr", "tw1", "kr1"])
hist_rv = RV[RV.nx < str(ASOF.date())]
both_dn2 = hist_rv[(hist_rv.tw1 <= -2) & (hist_rv.kr1 <= -2)]
cols = ["^N225", "^KS11", "^TWII", "^HSI", "^STI", "^JKSE", "^KLSE", "^NSEI", "^AXJO", "^SET.BK"]
y = A.loc[PREV, cols]
z = A.loc[ASOF, cols]
ok = y.notna() & z.notna()
out["reversal"] = dict(n_up_days=int(len(hist_rv)), n_next_both_le_m2=int(len(both_dn2)), rows_both=both_dn2.values.tolist(),
                       med_tw1=r2(hist_rv.tw1.median()), med_kr1=r2(hist_rv.kr1.median()),
                       today=dict(zip(cols, [r2(v) for v in z])), yesterday=dict(zip(cols, [r2(v) for v in y])),
                       xcorr=r2(np.corrcoef(y[ok], z[ok])[0, 1]), n_markets=int(ok.sum()))
# daily cross-section correlation history (same 10 markets, both days complete)
cc = []
for i in range(1, len(A)):
    a, b_ = A.iloc[i - 1][cols], A.iloc[i][cols]
    m = a.notna() & b_.notna()
    if m.sum() >= 8:
        cc.append((A.index[i], np.corrcoef(a[m], b_[m])[0, 1]))
CC = pd.Series(dict(cc)).dropna()
out["reversal"]["xcorr_hist_n"] = int((CC.index < ASOF).sum())
out["reversal"]["xcorr_n_le_today"] = int((CC[CC.index < ASOF] <= CC.loc[ASOF]).sum()) if ASOF in CC.index else None
# 2-day net for TW/KR
for t in ["^TWII", "^KS11", "^N225", "^KLSE", "^NSEI"]:
    s = px[t].dropna()
    out["reversal"].setdefault("two_day", {})[t] = r2((s.loc[ASOF] / s.iloc[-3] - 1) * 100)

# ---------- 4. Intraday path 1321 vs 1306 (60m bars, JST)
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    prevday = x[x.index.normalize() == pd.Timestamp(PREV.date(), tz="UTC")]
    pc = float(prevday.close.iloc[-1])
    bars[tk] = dict(prev_last_bar=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), low_pct=r2((float(day.low.min()) / pc - 1) * 100),
                    vol_by_bar=[int(v) for v in day.volume])
    # history: share of days where the last 3 bars (from 12:30 JST) fall by more than today's
    rows = []
    for d, g in x.groupby(x.index.normalize()):
        if len(g) < 6:
            continue
        am = float(g.close.iloc[2])  # close of bar starting 11:00 JST (morning close)
        rows.append((d, (float(g.close.iloc[-1]) / am - 1) * 100))
    P = pd.Series(dict(rows))
    td = P.loc[pd.Timestamp(ASOF.date(), tz="UTC")]
    h = P[P.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["pm_move"] = r2(td)
    bars[tk]["pm_n"] = int(len(h))
    bars[tk]["pm_n_le_today"] = int((h <= td).sum())
    bars[tk]["first"] = str(h.index[0].date())
p21 = dict(bars["1321.T"]["path"]); p06 = dict(bars["1306.T"]["path"])
bars["gap_path"] = [[k_, r2(p21[k_] - p06[k_])] for k_ in p21 if k_ in p06]
out["bars"] = bars
out["n225_bar"] = dict(open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]),
                       open_pct=r2((op["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100), high_pct=r2((hi["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100),
                       low_pct=r2((lo["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100))

# ---------- 5. Risk mix: ETFs vs TOPIX (reported)
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "1570.T"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]), vs_topix=r2(r.loc[ASOF] - topix_today), sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()),
                  vol=int(daily[(daily.ticker == t) & (daily.date == ASOF)].volume.iloc[0]),
                  vol_med20=int(daily[(daily.ticker == t)].set_index("date").volume.iloc[-21:-1].median()))
out["risk_mix"] = mix
b = daily[(daily.ticker == "2510.T") & (daily.date >= "2026-12-12")][["date", "close", "volume"]]
out["bond_etf_recent"] = [[str(d.date()), r2(c), int(v)] for d, c, v in b.values]
fx = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "INR=X", "AUDUSD=X"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    fx[t] = dict(date=str(s.index[-1].date()), last=round(float(s.iloc[-1]), 4), d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()))
cn = px["CNY=X"].dropna()
fx["CNY=X"]["low_since"] = str(cn[(cn <= cn.iloc[-1]) & (cn.index < cn.index[-1])].index.max().date()) if (cn.iloc[:-1] <= cn.iloc[-1]).any() else "取得データで最低"
fx["CNY=X"]["first"] = str(cn.index[0].date())
out["fx"] = fx

# SoftBank G intraday high vs estimated margin cost (12/21 application day)
mr0 = json.load(open(D + "margin_report.json"))
sbg_cost = [x for x in mr0["top"] if x["code"] == "9984"][0]["est_cost"]
out["sbg_vs_cost"] = dict(high=r2(hi["9984.T"].loc[ASOF]), low=r2(lo["9984.T"].loc[ASOF]), open=r2(op["9984.T"].loc[ASOF]), close=r2(px["9984.T"].loc[ASOF]),
                          est_cost=sbg_cost, high_vs_cost=r2((hi["9984.T"].loc[ASOF] / sbg_cost - 1) * 100),
                          close_vs_cost=r2((px["9984.T"].loc[ASOF] / sbg_cost - 1) * 100),
                          high_to_close=r2((px["9984.T"].loc[ASOF] / hi["9984.T"].loc[ASOF] - 1) * 100))
s9 = px["9984.T"].dropna()
rng = ((hi["9984.T"] - px["9984.T"]) / px["9984.T"].shift(1) * 100).dropna()
rng = rng[rng.index >= START]
out["sbg_vs_cost"]["high_minus_close_pct_of_prev"] = r2(rng.loc[ASOF])
out["sbg_vs_cost"]["n_hist"] = int((rng.index < ASOF).sum())
out["sbg_vs_cost"]["n_ge_today"] = int((rng[rng.index < ASOF] >= rng.loc[ASOF]).sum())
# ETF note: several TSE ETFs lack a 12/21 row in today's data, so their d1 is a 2-day change
out["etf_missing_1221"] = [t for t in ["2516.T", "1343.T", "1489.T", "2510.T", "1545.T", "1570.T", "1357.T"] if pd.Timestamp("2026-12-21") not in px[t].dropna().index]

# ---------- 6. Margin: stock-level application-day breadth; TEL/Advantest/Kioxia paths
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())
mh = []
for i in range(max(1, len(dates) - 8), len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    yv = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    tx, ty = float(x.sum()), float(ms[ms.date == dates[i - 1]]["buy_shs"].sum())
    vx = float(ms[ms.date == dates[i]]["buy_val"].sum())
    vy = float(ms[ms.date == dates[i - 1]]["buy_val"].sum())
    mh.append([str(pd.Timestamp(dates[i]).date()), int((x > yv).sum()), int((x < yv).sum()), r2((tx / ty - 1) * 100), r2((vx / vy - 1) * 100),
               r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"],
                      r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
out["margin_top_agg"] = mr["top_agg"]
out["margin_total"] = mr["total"] | {"series_buy_oku": None, "series_ratio": None}
paths = {}
for code, t in [("285A", "285A.T"), ("8035", "8035.T"), ("6857", "6857.T"), ("9984", "9984.T")]:
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").tail(8)
    paths[t] = [[str(d.date()), int(bs), r2(px[t].get(d)), r2(px[t].pct_change().get(d) * 100 if d in px[t].index else None)] for d, bs in kx[["date", "buy_shs"]].values]
out["margin_paths"] = paths
# weekly ratio history: how often the ratio fell by >= today's drop in one week
wk = pd.DataFrame(mr["total"]["series_ratio"], columns=["d", "ratio"]).set_index("d")["ratio"]
dr = wk.diff().dropna()
out["margin_ratio_change"] = dict(last=r2(wk.iloc[-1]), prev=r2(wk.iloc[-2]), chg=r2(dr.iloc[-1]), n=int(len(dr) - 1),
                                  n_le=int((dr.iloc[:-1] <= dr.iloc[-1]).sum()), first=str(wk.index[0]))
mw = pd.read_parquet(D + "margin_weekly.parquet")
out["margin_weekly_cols"] = list(mw.columns)
out["margin_weekly_tail"] = json.loads(mw.tail(3).to_json(orient="records", date_format="iso"))

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k_: v for k_, v in out.items() if k_ not in ("snapshot",)}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))

# ---------- 7. ETFs lacking a 12/21 row: estimate 12/22 one-day change using the 12/21 one-day change published in the 12/21 edition
#            (computed from the 12/21 data at that time). TOPIX 2-day uses reported 3,844.38 (12/18) -> 3,921.51 (12/22).
prev_ed_d1 = {"2516.T": 2.52, "1343.T": -0.25, "1489.T": 1.58}
est = {}
for t, d1_prev in prev_ed_d1.items():
    s = px[t].dropna()
    two = float(s.loc[ASOF] / s.loc[pd.Timestamp("2026-12-18")] - 1) * 100
    est[t] = dict(name=idx[t], two_day=r2(two), d1_1221_prev_edition=d1_prev, est_d1_1222=r2(((1 + two / 100) / (1 + d1_prev / 100) - 1) * 100))
est["TOPIX"] = dict(two_day=r2((3921.51 / 3844.38 - 1) * 100), d1_1222=r2(topix_today))
out["etf_est"] = est
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(est, ensure_ascii=False))
