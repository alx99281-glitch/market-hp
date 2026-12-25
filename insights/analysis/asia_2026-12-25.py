"""Japan & Asia edition 2026-12-25 (Fri, Christmas Day): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-25 10:12 UTC, manually triggered because the scheduled data was
from 01:48 UTC). Open today: Tokyo, Shanghai (and Thailand). Closed: Hong Kong, Korea, India, Singapore, Australia, Indonesia, US (Christmas).
Taiwan has no 12/25 row in the data. daily-review/data/prices_jp.parquet ends 12/24, so today's constituent breadth is the reported value
(Fisco: 88 up / 134 down / 3 unch among Nikkei 225 constituents; Prime 708 up / 776 down / 65 unch, Kabutan). TOPIX reported 3,925.33 -> 3,910.96.
SOX/S&P500 are the 12/24 US closes (half day).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-25")
PREV = pd.Timestamp("2026-12-24")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-25.json"
TOPIX = {"2026-12-23": 3899.59, "2026-12-24": 3925.33, "2026-12-25": 3910.96}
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
out["open_today"] = sorted(daily[daily.date == ASOF].ticker.tolist())

idx = {"^N225": "日経平均", "000001.SS": "上海総合", "000300.SS": "CSI300", "^SET.BK": "SET",
       "^TWII": "台湾加権", "^KS11": "KOSPI", "^HSI": "ハンセン", "^NSEI": "Nifty50",
       "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン", "9984.T": "ソフトバンクG",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット", "2558.T": "S&P500ETF(東証)",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "JPY=X": "ドル円", "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "BTC-USD": "ビットコイン"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30 or s.index[-1] != ASOF or s.index[-2] != PREV:
        snap[t] = dict(name=name, note="no 12/24-12/25 pair", last=str(s.index[-1].date()) if len(s) else None)
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, close=r2(s.iloc[-1]), prev_close=r2(s.iloc[-2]), d1=r2(cur), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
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

# ---------- 1. Semis: did Tokyo chip names fall more than the overnight SOX (-0.9%) implies? (chip-bill signing intention)
sox = px["^SOX"].dropna(); soxr = sox.pct_change() * 100
spx = px["^GSPC"].dropna(); spxr = spx.pct_change() * 100
names = {"^N225": "日経平均", "000001.SS": "上海総合", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト",
         "4062.T": "イビデン", "285A.T": "キオクシア", "9984.T": "ソフトバンクG"}
resid = {}
for t, nm in names.items():
    s = px[t].dropna()
    r = s.pct_change() * 100
    R = pd.DataFrame(dict(r=r))
    R = R[R.index >= START]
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
    # residuals over the bill week (12/21 house passage -> 12/22, 12/23, 12/24, 12/25 sessions)
    b = np.polyfit(H["sox"], H.r, 1)
    wk = R[R.index >= "2026-12-22"]
    wres = (wk.r - (b[0] * wk.sox + b[1]))
    resid[t] = dict(name=nm, d1=r2(td.r), sox_prev=r2(td.sox), spx_prev=r2(td.spx), n=int(len(H)), sox_fit=res_d["sox"], spx_fit=res_d["spx"],
                    week_resid=[[str(d.date()), r2(a), r2(v)] for d, a, v in zip(wk.index, wk.r, wres)], week_resid_sum=r2(wres.sum()))
out["resid"] = resid
# week-to-date for chip names, from 12/19 close (Friday before the House vote)
wtd = {}
for t in ["^N225", "6857.T", "8035.T", "4062.T", "285A.T", "9984.T", "^SOX", "000001.SS"]:
    s = px[t].dropna()
    base = s[s.index <= "2026-12-19"].iloc[-1]
    wtd[t] = r2((s.iloc[-1] / base - 1) * 100)
out["wtd_from_1219"] = wtd
# 12/24 constituents (prices_jp) - other chip equipment names for the 12/22-12/24 stretch (no 12/25 rows)
eq = {"6920.T": "レーザーテック", "7735.T": "SCREEN", "6146.T": "ディスコ", "6526.T": "ソシオネクスト", "6723.T": "ルネサス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン"}
eqr = {}
for t, nm in eq.items():
    if t in jpx:
        s = jpx[t].dropna()
        base = s[s.index <= "2026-12-19"].iloc[-1]
        eqr[t] = dict(name=nm, to_1224=r2((s.loc[PREV] / base - 1) * 100))
out["equip_to_1224"] = eqr

# ---------- 2. Index vs breadth: Nikkei -0.61%, TOPIX -0.37%, Nikkei 225 constituents 88 up / 134 down (reported)
n = px["^N225"].dropna(); nr = n.pct_change() * 100
cons = [c for c in jpx.columns if c.endswith(".T") and not c.startswith(("1", "2"))] + ["2002.T", "2269.T", "2282.T", "2413.T", "2432.T", "2501.T", "2502.T", "2503.T", "2768.T", "2801.T", "2802.T", "2871.T", "2914.T", "285A.T"]
cons = sorted(set(c for c in cons if c in jpx))
cr = jpx[cons].pct_change() * 100
cnt = cr.notna().sum(axis=1)
upshare = (cr > 0).sum(axis=1) / cnt * 100
B = pd.DataFrame(dict(up=upshare, n=nr, cnt=cnt)).dropna()
B = B[(B.cnt >= 200) & (B.index >= START)]
today_up = 88 / 225 * 100
chg = float(n.loc[ASOF] - n.loc[PREV])
sel = B[(B.n < 0) & (B.n >= -1.0)]
out["breadth"] = dict(today_up_pct=r2(today_up), today_n=r2(nr.loc[ASOF]), n_hist=int(len(B)), first=str(B.index[0].date()), cnt_check=int(B.cnt.iloc[-1]),
                      n_down_0_1=int(len(sel)), med_up_when_down_0_1=r2(sel.up.median()),
                      n_down_0_1_up_ge_today=int((sel.up >= today_up).sum()))
out["nt"] = dict(nt_prev=round(float(n.loc[PREV]) / TOPIX["2026-12-24"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-25"], 3),
                 topix_pct=r2((TOPIX["2026-12-25"] / TOPIX["2026-12-24"] - 1) * 100), n225_pct=r2(nr.loc[ASOF]), n225_chg=r2(chg),
                 adv_share=r2(129 / -chg * 100), top2_share=r2(201 / -chg * 100), ex_top2_pct=r2((chg + 201) / n.loc[PREV] * 100))
# 1306/1321 60-minute bars
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    prevday = x[x.index.normalize() == pd.Timestamp(PREV.date(), tz="UTC")]
    pc = float(prevday.close.iloc[-1])
    bars[tk] = dict(prev_last_bar=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), low_pct=r2((float(day.low.min()) / pc - 1) * 100),
                    low_bar=(day.low.idxmin() + pd.Timedelta(hours=9)).strftime("%H:%M"),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    vol_by_bar=[int(v) for v in day.volume], vol_day=int(day.volume.sum()))
    dv = x.groupby(x.index.normalize()).volume.sum()
    hist = dv[dv.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["vol_med20"] = int(hist.iloc[-20:].median())
    bars[tk]["vol_ratio_med20"] = r2(bars[tk]["vol_day"] / bars[tk]["vol_med20"] * 100)
    bars[tk]["vol_rank_low"] = int((hist <= bars[tk]["vol_day"]).sum()); bars[tk]["vol_hist_n"] = int(len(hist))
    bars[tk]["vol_hist_first"] = str(hist.index[0].date())
out["bars"] = bars
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_last_date=str(nkd.index[-1].date()), cme_last=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]),
                  gap=r2(nkd.iloc[-1] - n.loc[ASOF]), open=r2(op["^N225"].loc[ASOF]), open_vs_cme=r2(op["^N225"].loc[ASOF] - nkd.iloc[-1]))

# ---------- 3. Thin Christmas trading and year-end: Nikkei from Dec 25 (or last session on/before) to the year's last session; 1306 volume
ye = []
for y in range(2000, 2026):
    s = n[(n.index.year == y)]
    a = s[s.index <= pd.Timestamp(f"{y}-12-25")]
    if not len(a) or s.index[-1] <= a.index[-1]:
        continue
    e = s.iloc[-1]
    nx = n[n.index.year == y + 1]
    f5 = (nx.iloc[4] / e - 1) * 100 if len(nx) > 4 else np.nan
    # was the Dec-25 reference day a down day?
    dd = (a.iloc[-1] / s[s.index < a.index[-1]].iloc[-1] - 1) * 100
    ye.append([y, str(a.index[-1].date()), str(s.index[-1].date()), r2(dd), r2((e / a.iloc[-1] - 1) * 100), r2(f5)])
Y = pd.DataFrame(ye, columns=["y", "d0", "d1", "d0_ret", "to_ye", "next5"])
dn = Y[Y.d0_ret < 0]
out["year_end"] = dict(rows=ye, n=len(Y), n_pos=int((Y.to_ye > 0).sum()), median=r2(Y.to_ye.median()),
                       n_d0_down=int(len(dn)), n_pos_after_down=int((dn.to_ye > 0).sum()), med_after_down=r2(dn.to_ye.median()),
                       next5_median=r2(Y.next5.median()), n_next5_pos=int((Y.next5 > 0).sum()), n_next5=int(Y.next5.notna().sum()))
s26 = n[n.index.year == 2026]
n25 = n[n.index.year == 2025].iloc[-1]
out["year_end"]["ytd_2026"] = r2((n.loc[ASOF] / n25 - 1) * 100)
out["year_end"]["n25_close"] = r2(n25)
out["year_end"]["high_2026"] = r2(s26.max()); out["year_end"]["high_2026_date"] = str(s26.idxmax().date())
out["year_end"]["from_high"] = r2((n.loc[ASOF] / s26.max() - 1) * 100)
out["year_end"]["dist_to_60000"] = r2(n.loc[ASOF] - 60000)
out["year_end"]["low_today"] = r2(lo["^N225"].loc[ASOF])
# 1306 daily volume history (Yahoo daily parquet has volume?) -> use 60m sums above; also check last Christmas-like thin days
# ---------- 4. China: yuan stronger two days running while Shanghai fell
cny = px["CNY=X"].dropna(); cr_ = cny.pct_change() * 100
sh = px["000001.SS"].dropna(); shr = sh.pct_change() * 100
C = pd.DataFrame(dict(cny=cr_, sh=shr)).dropna()
C = C[C.index >= "2015-01-01"]
td = C.loc[ASOF]
H = C[C.index < ASOF]
sdc = float(H.cny.iloc[-250:].std())
cond = (H.cny <= td.cny) & (H.sh <= td.sh)
c2 = (cny.iloc[-1] / cny.iloc[-3] - 1) * 100
out["china"] = dict(cny_last=round(float(cny.iloc[-1]), 4), cny_prev=round(float(cny.iloc[-2]), 4), cny_d1=r2(td.cny), cny_sigma=r2(td.cny / sdc),
                    cny_2d=r2(c2), cny_min_since=None, sh_d1=r2(td.sh), corr_250=r2(H.cny.iloc[-250:].corr(H.sh.iloc[-250:])),
                    n_hist=int(len(H)), n_cny_le=int((H.cny <= td.cny).sum()), n_combo=int(cond.sum()),
                    dates_combo=[str(d.date()) for d in H[cond].index][-10:],
                    sh_d5=r2((sh.iloc[-1] / sh.iloc[-6] - 1) * 100))
# lowest USD/CNY since when?
prior = cny[cny.index < ASOF]
lower = prior[prior <= cny.iloc[-1]]
out["china"]["cny_lower_last_date"] = str(lower.index[-1].date()) if len(lower) else "none since 2001"
out["china"]["cny_dates_note"] = [[str(d.date()), round(float(v), 4)] for d, v in cny.iloc[-5:].items()]
csi = px["000300.SS"].dropna()
out["china"]["csi300_d1"] = r2(csi.pct_change().iloc[-1] * 100) if csi.index[-1] == ASOF else None

# ---------- 5. Margin: dip-buying in chip names (stock-level, application-date basis, 12/24)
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
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").tail(7)
    paths[t] = [[str(d.date()), int(bs), int(ss), r2(px[t].get(d)), r2(px[t].pct_change().get(d) * 100 if d in px[t].index else None)]
                for d, bs, ss in kx[["date", "buy_shs", "sell_shs"]].values]
out["margin_paths"] = paths
# chip names: summed buy shares change over 5 sessions vs price change
chip = {}
for code, t in [("6857", "6857.T"), ("8035", "8035.T"), ("285A", "285A.T"), ("4062", "4062.T")]:
    kx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")
    b = kx.buy_shs
    s = px[t].dropna()
    chip[t] = dict(buy_chg_5d=r2((b.iloc[-1] / b.iloc[-6] - 1) * 100), px_chg_5d_to_1224=r2((s.loc[PREV] / s.loc[b.index[-6]] - 1) * 100),
                   up_days_buy=int((b.diff().iloc[-5:] > 0).sum()))
    # in history: share of days where buy shares rose on a down day
    pr = s.pct_change().reindex(b.index)
    bd = b.diff()
    m = pd.DataFrame(dict(pr=pr, bd=bd)).dropna()
    chip[t]["hist_days"] = int(len(m))
    chip[t]["p_buy_up_on_down_day"] = r2(((m.pr < 0) & (m.bd > 0)).sum() / max(1, (m.pr < 0).sum()) * 100)
out["chip_margin"] = chip
# ---------- FX
fx = {}
for t in ["JPY=X", "CNY=X", "KRW=X", "TWD=X", "INR=X"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    fx[t] = dict(date=str(s.index[-1].date()), last=round(float(s.iloc[-1]), 4), d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()),
                 d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["fx"] = fx
mix = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "2558.T", "3350.T", "1570.T"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    if s.index[-1] == ASOF and s.index[-2] == PREV:
        mix[t] = dict(name=idx[t], d1=r2(r.loc[ASOF]), vs_topix=r2(r.loc[ASOF] - out["nt"]["topix_pct"]), sigma=r2(r.loc[ASOF] / r.iloc[-251:-1].std()))
out["risk_mix"] = mix
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot", "open_today")}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
