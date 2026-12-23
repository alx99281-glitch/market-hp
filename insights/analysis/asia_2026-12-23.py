"""Japan & Asia edition 2026-12-23 (Wed): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-23 10:13 UTC, manually triggered because the scheduled data was
from 01:46 UTC). The 10:13 fetch lacks the 12/22 row for many tickers; run asia_2026-12-23_patch.py first (fills 12/22 from the earlier
01:46 UTC commit, the 12/22 edition's saved closes, and prices_jp). daily-review/data/prices_jp.parquet ends 12/22 (today's constituent
breadth/sector moves are NOT computed; reported values are used). SoftBank G (9984.T) 12/23 close in the data equals the 12/22 close while
the day's low is 4,241, so it is treated as unreliable and not used.
TOPIX history uses the TOPIX ETF 1306.T (prices_jp) as a proxy; today's TOPIX is the reported 3,921.51 -> 3,899.59.
Reported: Advantest ~373 yen, Advantest + Tokyo Electron ~478 yen of the Nikkei's -816.97; top-5 negative ~600 yen (Fisco/Kabutan);
Prime 712 up / 764 down / 72 unch, turnover ~6.2437 trn yen (Kabutan); Nikkei 225 constituents 76 up / 147 down (Fisco).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-23")
PREV = pd.Timestamp("2026-12-22")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-23.json"
TOPIX = {"2026-12-18": 3844.38, "2026-12-21": 3909.69, "2026-12-22": 3921.51, "2026-12-23": 3899.59}
out = {}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
vo = daily.pivot_table(index="date", columns="ticker", values="volume")
intr = pd.read_parquet(D + "intraday_60m.parquet")
intr["date"] = pd.to_datetime(intr["date"], utc=True)
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jp["date"] = pd.to_datetime(jp["date"])
jpx = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jp["date"].max().date())

idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット", "2558.T": "S&P500ETF(東証)",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "JPY=X": "ドル円", "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "GC=F": "金先物",
       "BZ=F": "ブレント原油", "NG=F": "天然ガス", "HG=F": "銅", "BTC-USD": "ビットコイン"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30 or s.index[-1] != ASOF or s.index[-2] != PREV:
        snap[t] = dict(name=name, note="no 12/22-12/23 pair")
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, close=r2(s.iloc[-1]), prev_close=r2(s.iloc[-2]), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100),
                   d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap
us = {}
for t in ["^SOX", "^GSPC", "^NDX", "^VIX"]:
    s = px[t].dropna()
    us[t] = dict(date=str(s.index[-1].date()), close=r2(s.iloc[-1]), d1=r2(s.pct_change().iloc[-1] * 100))
out["us_overnight"] = us

# ---------- 1. Nikkei vs TOPIX, 1 day and 2 days
n = px["^N225"].dropna()
nr = n.pct_change() * 100
tp = jpx["1306.T"].dropna()
tr = tp.pct_change() * 100
t1 = (TOPIX["2026-12-23"] / TOPIX["2026-12-22"] - 1) * 100
t2 = (TOPIX["2026-12-23"] / TOPIX["2026-12-21"] - 1) * 100
n1 = float(nr.loc[ASOF]); n2 = float((n.loc[ASOF] / n.loc[pd.Timestamp("2026-12-21")] - 1) * 100)
chg = float(n.loc[ASOF] - n.loc[PREV])
S = pd.DataFrame(dict(n=nr, t=tr)).dropna()
S = S[S.index >= START]
brk = S.index.get_loc(pd.Timestamp("2026-04-01"))
S = S.drop(S.index[max(0, brk - 7):brk + 1])
S["n2"] = (1 + S.n / 100).rolling(2).apply(np.prod) * 100 - 100
S["t2"] = (1 + S.t / 100).rolling(2).apply(np.prod) * 100 - 100
S["spr2"] = S.n2 - S.t2
S = S.dropna()
spr2 = n2 - t2
sel = S[(S.spr2 <= spr2) & (S.n < 0)]
# de-cluster: keep first day of each 3-day cluster
keep = []
for d in sel.index:
    if not keep or (S.index.get_loc(d) - S.index.get_loc(keep[-1])) > 2:
        keep.append(d)
rows = []
for d in keep:
    i = n.index.get_loc(d); j = tp.index.get_loc(d)
    f5 = (n.iloc[i + 5] / n.iloc[i] - 1) * 100 if i + 5 < len(n) else np.nan
    g5 = (tp.iloc[j + 5] / tp.iloc[j] - 1) * 100 if j + 5 < len(tp) else np.nan
    rows.append([str(d.date()), r2(S.loc[d, "n2"]), r2(S.loc[d, "t2"]), r2(S.loc[d, "spr2"]), r2(f5), r2(g5)])
F = pd.DataFrame(rows, columns=["d", "n2", "t2", "spr2", "n5", "t5"])
out["nt"] = dict(n225_chg=r2(chg), n225_pct=r2(n1), topix_pct=r2(t1), spread1=r2(n1 - t1), n225_2d=r2(n2), topix_2d=r2(t2), spread2=r2(spr2),
                 nt_1221=round(float(n.loc[pd.Timestamp("2026-12-21")]) / TOPIX["2026-12-21"], 3),
                 nt_prev=round(float(n.loc[PREV]) / TOPIX["2026-12-22"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-23"], 3),
                 adv_share=r2(373 / -chg * 100), two_share=r2(478 / -chg * 100), top5_share=r2(600 / -chg * 100),
                 ex_two_yen=r2(chg + 478), ex_two_pct=r2((chg + 478) / n.loc[PREV] * 100),
                 ex_top5_yen=r2(chg + 600), ex_top5_pct=r2((chg + 600) / n.loc[PREV] * 100),
                 n_hist=int(len(S)), first=str(S.index[0].date()), n_episodes=len(rows), rows=rows,
                 med_n5=r2(F.n5.median()), med_t5=r2(F.t5.median()), n_n5_gt_t5=int((F.n5 > F.t5).sum()), n_n5_pos=int((F.n5 > 0).sum()),
                 n_fwd=int(F.n5.notna().sum()))
out["n225_bar"] = dict(open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]), close=r2(n.loc[ASOF]),
                       open_pct=r2((op["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100), high_pct=r2((hi["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100),
                       low_pct=r2((lo["^N225"].loc[ASOF] / n.loc[PREV] - 1) * 100),
                       close_pos_in_range=r2((n.loc[ASOF] - lo["^N225"].loc[ASOF]) / (hi["^N225"].loc[ASOF] - lo["^N225"].loc[ASOF]) * 100))
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]), gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100))
# contribution check from prices: yen move x (yesterday's reported contribution / yesterday's yen move)
out["contrib_check"] = dict(adv_yen_move=r2(px["6857.T"].loc[PREV] - px["6857.T"].loc[ASOF]), tel_yen_move=r2(px["8035.T"].loc[PREV] - px["8035.T"].loc[ASOF]),
                            adv_est=r2((px["6857.T"].loc[PREV] - px["6857.T"].loc[ASOF]) * 235 / 1090),
                            tel_est=r2((px["8035.T"].loc[PREV] - px["8035.T"].loc[ASOF]) * 139 / 280))

# ---------- 2. Chip stocks vs overnight SOX (12/22 -4.57%)
sox = px["^SOX"].dropna()
soxr = sox.pct_change() * 100
names = {"2330.TW": "TSMC", "000660.KS": "SKハイニックス", "005930.KS": "サムスン電子", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト",
         "4062.T": "イビデン", "285A.T": "キオクシア", "^TWII": "台湾加権", "^KS11": "KOSPI", "^N225": "日経平均"}
resid = {}
for t, nm in names.items():
    s = px[t].dropna()
    r = s.pct_change() * 100
    rr = []
    for d, v in r.items():
        if d < pd.Timestamp(START):
            continue
        prior = soxr[soxr.index < d].dropna()
        if len(prior):
            rr.append((d, v, prior.iloc[-1], prior.index[-1]))
    R = pd.DataFrame(rr, columns=["d", "r", "sox", "sd"]).set_index("d").dropna(subset=["r", "sox"])
    H = R[R.index < ASOF]
    b = np.polyfit(H.sox, H.r, 1)
    H_res = H.r - (b[0] * H.sox + b[1])
    td = R.loc[ASOF]
    res = td.r - (b[0] * td.sox + b[1])
    sd = float(H_res.iloc[-250:].std())
    # analog: days after SOX <= -4%
    an = H[H.sox <= -4]
    resid[t] = dict(name=nm, d1=r2(td.r), sox_prev=r2(td.sox), sox_date=str(td.sd.date()), beta=r2(b[0]), expected=r2(b[0] * td.sox + b[1]),
                    resid=r2(res), resid_sigma=r2(res / sd), n=int(len(H)), n_resid_le_today=int((H_res <= res).sum()),
                    n_after_sox_le_m4=int(len(an)), med_after_sox_le_m4=r2(an.r.median()), n_worse_after=int((an.r <= td.r).sum()))
out["chip_resid"] = resid

# ---------- 3. Asia split: Korea/HK up while Taiwan/Japan down
cols = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^STI", "^JKSE", "^KLSE", "^NSEI", "^AXJO"]
A = pd.DataFrame({k: px[k].dropna().pct_change() * 100 for k in cols})
A = A[A.index >= "2010-01-01"]
out["asia_today"] = {k: r2(A.loc[ASOF, k]) for k in cols}
B = A.dropna(subset=["^KS11", "^TWII", "^HSI"])
B = B.assign(kt=B["^KS11"] - B["^TWII"])
kt = float(B.loc[ASOF, "kt"])
hk = B[B.index < ASOF]
out["split"] = dict(kospi_minus_taiex=r2(kt), n_hist=int(len(hk)), first=str(hk.index[0].date()),
                    n_kt_ge_today=int((hk.kt >= kt).sum()),
                    dates_kt_ge_today=[str(d.date()) for d in hk[hk.kt >= kt].index],
                    n_tw_le_m3_and_ks_up_and_hk_up=int(((hk["^TWII"] <= -3) & (hk["^KS11"] > 0) & (hk["^HSI"] > 0)).sum()),
                    dates_combo=[str(d.date()) for d in hk[(hk["^TWII"] <= -3) & (hk["^KS11"] > 0) & (hk["^HSI"] > 0)].index],
                    n_tw_le_m3=int((hk["^TWII"] <= -3).sum()))
# correlation with yesterday's cross-section
y = A.loc[PREV, cols]; z = A.loc[ASOF, cols]; ok = y.notna() & z.notna()
out["split"]["xcorr_vs_prev"] = r2(np.corrcoef(y[ok], z[ok])[0, 1])
# Samsung vs Hynix vs TSMC 2 days
out["chip_2d"] = {t: dict(d1=r2((px[t].loc[ASOF] / px[t].loc[PREV] - 1) * 100), d2=r2((px[t].loc[ASOF] / px[t].loc[pd.Timestamp("2026-12-21")] - 1) * 100))
                  for t in ["2330.TW", "005930.KS", "000660.KS", "6857.T", "8035.T", "285A.T", "4062.T"]}

# ---------- 4. Taiwan 2-day drop since 2010 and forward
tw = px["^TWII"].dropna(); tw = tw[tw.index >= "2010-01-01"]
tw2 = (tw / tw.shift(2) - 1) * 100
cur2 = float(tw2.loc[ASOF])
hist = tw2[tw2.index < ASOF].dropna()
ev = []
for d in hist[hist <= cur2].index:
    if ev and tw.index.get_loc(d) - tw.index.get_loc(pd.Timestamp(ev[-1][0])) <= 5:
        continue
    i = tw.index.get_loc(d)
    f5 = (tw.iloc[i + 5] / tw.iloc[i] - 1) * 100 if i + 5 < len(tw) else np.nan
    f20 = (tw.iloc[i + 20] / tw.iloc[i] - 1) * 100 if i + 20 < len(tw) else np.nan
    ev.append([str(d.date()), r2(hist.loc[d]), r2(f5), r2(f20)])
E = pd.DataFrame(ev, columns=["d", "d2", "f5", "f20"])
tw_r = tw.pct_change() * 100
out["tw2"] = dict(two_day=r2(cur2), pts=r2(tw.loc[ASOF] - tw.loc[pd.Timestamp("2026-12-21")]), n_hist=int(len(hist)), first=str(hist.index[0].date()),
                  n_days_le=int((hist <= cur2).sum()), episodes=ev, n_ep=len(ev), med_f5=r2(E.f5.median()), med_f20=r2(E.f20.median()),
                  n_f5_pos=int((E.f5 > 0).sum()), n_f20_pos=int((E.f20 > 0).sum()),
                  d1_sigma=r2(tw_r.loc[ASOF] / tw_r[tw_r.index < ASOF].iloc[-250:].std()),
                  open_to_close=r2((tw.loc[ASOF] / op["^TWII"].loc[ASOF] - 1) * 100),
                  close_vs_low=r2((tw.loc[ASOF] / lo["^TWII"].loc[ASOF] - 1) * 100),
                  d21=r2((tw.loc[ASOF] / tw.iloc[-22] - 1) * 100), from_high_60=r2((tw.loc[ASOF] / tw.iloc[-60:].max() - 1) * 100),
                  high_60_date=str(tw.iloc[-60:].idxmax().date()))

# ---------- 5. Defensive mix, intraday path, volumes
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "2558.T", "1570.T", "1357.T"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    ok_prev = s.index[-2] == PREV
    mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]) if ok_prev else None, vs_topix=r2(r.loc[ASOF] - t1) if ok_prev else None,
                  sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()) if ok_prev else None,
                  vol=int(vo[t].loc[ASOF]) if not np.isnan(vo[t].loc[ASOF]) else None, vol_med20=int(vo[t].dropna().iloc[-21:-1].median()))
out["risk_mix"] = mix
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    prevday = x[x.index.normalize() == pd.Timestamp(PREV.date(), tz="UTC")]
    pc = float(prevday.close.iloc[-1])
    bars[tk] = dict(prev_last_bar=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    vol_by_bar=[int(v) for v in day.volume], vol_day=int(day.volume.sum()))
    dv = x.groupby(x.index.normalize()).volume.sum()
    dv = dv[dv.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["vol_med20"] = int(dv.iloc[-20:].median())
    bars[tk]["vol_rank_in_hist"] = int((dv <= bars[tk]["vol_day"]).sum()); bars[tk]["vol_hist_n"] = int(len(dv))
    bars[tk]["vol_hist_first"] = str(dv.index[0].date())
out["bars"] = bars
fx = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "INR=X"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    fx[t] = dict(date=str(s.index[-1].date()), last=round(float(s.iloc[-1]), 4), d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()),
                 d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100))
out["fx"] = fx

# ---------- 6. Margin: Advantest dip-buying on 12/22 and today's move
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
for code, t in [("6857", "6857.T"), ("8035", "8035.T"), ("285A", "285A.T")]:
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").tail(10)
    paths[t] = [[str(d.date()), int(bs), int(ss), r2(px[t].get(d)), r2(px[t].pct_change().get(d) * 100 if d in px[t].index else None)]
                for d, bs, ss in kx[["date", "buy_shs", "sell_shs"]].values]
out["margin_paths"] = paths
# Advantest: how often buy shares rose >= 9% in a day in the stock-level history, and what the price did on that day
adv = ms[ms.code.astype(str).str.startswith("6857")].sort_values("date").set_index("date")
ach = adv.buy_shs.pct_change() * 100
out["adv_buy_jump"] = dict(hist_days=int(ach.notna().sum()), n_ge_9=int((ach >= 9).sum()), dates_ge_9=[str(d.date()) for d in ach[ach >= 9].index])
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "snapshot"}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
