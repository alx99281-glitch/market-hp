"""Japan & Asia edition 2026-12-15: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-15 10:13 UTC, manually triggered, after the Asian closes)
and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + TOPIX-17 sector ETFs; includes 12/15).
Reported values (TOPIX close, contributions, turnover, JGB yield, Korea flows) are cited in the edition JSON, not computed here.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-15")
PREV = pd.Timestamp("2026-12-14")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-15.json"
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
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jpc.index.max().date())
names = json.load(open(D + "jp_names.json")) if True else {}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def rets(t, frame=None):
    s = (px if frame is None else frame)[t].dropna()
    r = (s.pct_change() * 100).dropna()
    return s, r[r.index >= START]


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "BTC-USD": "ビットコイン",
       "NVDA": "エヌビディア", "^SOX": "SOX指数", "MU": "マイクロン", "ORCL": "オラクル", "TSM": "TSMC ADR", "^GSPC": "S&P500",
       "^NDX": "ナスダック100", "KRE": "米地銀ETF", "XLF": "米金融ETF", "^TNX": "米10年金利", "^VIX": "VIX"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s, r = rets(t)
    if len(r) < 30:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    d = s.index[-1]
    prev = float(s.iloc[-2])
    hh, ll, oo = hi[t].get(d, np.nan), lo[t].get(d, np.nan), op[t].get(d, np.nan)
    snap[t] = dict(name=nm, date=str(d.date()), close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]),
                   sigma=r2(cur / sd), n_as_big_3y=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()), n_days=int(len(h)),
                   open_pct=r2((oo / prev - 1) * 100), high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                   from_3y_high=r2((s.iloc[-1] / s[s.index >= START].max() - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Asia: Japan fell less than Korea/Taiwan; how each market moved vs prior US session (SOX / NDX beta)
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^AXJO"]
s_sox, r_sox = rets("^SOX")
s_ndx, r_ndx = rets("^NDX")


def vs_us(t, rus, frame=None):
    s, r = rets(t, frame)
    mp = {}
    for d in r.index:
        u = rus.index[rus.index < d]
        if len(u):
            mp[d] = float(rus.loc[u[-1]])
    A = pd.DataFrame(dict(y=r, x=pd.Series(mp))).dropna()
    fit = A.iloc[-251:-1]
    beta = float(np.cov(fit.y, fit.x)[0, 1] / fit.x.var())
    alpha = float(fit.y.mean() - beta * fit.x.mean())
    rs = A.y - (alpha + beta * A.x)
    rsd = float(rs.iloc[-251:-1].std())
    return dict(date=str(A.index[-1].date()), d1=r2(A.y.iloc[-1]), us_prev=r2(A.x.iloc[-1]), beta=r2(beta),
                expected=r2(alpha + beta * A.x.iloc[-1]), resid=r2(rs.iloc[-1]), resid_sigma=r2(rs.iloc[-1] / rsd),
                corr=r2(fit.y.corr(fit.x)))


out["asia_vs_sox"] = {t: dict(name=idx[t], **vs_us(t, r_sox)) for t in asia}
out["asia_vs_ndx"] = {t: dict(name=idx[t], **vs_us(t, r_ndx)) for t in asia}
out["chips_vs_sox"] = {t: dict(name=idx[t], **vs_us(t, r_sox)) for t in ["6857.T", "8035.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW"]}
# Past days: SOX prior session <= -3%. How often Nikkei fell less than KOSPI and TAIEX
RA = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in asia})
RA = RA[RA.index >= START]
mp = {}
for d in RA.index:
    u = r_sox.index[r_sox.index < d]
    if len(u):
        mp[d] = float(r_sox.loc[u[-1]])
RA["sox_prev"] = pd.Series(mp)
sx = RA[(RA.sox_prev <= -3) & (RA.index < ASOF)].dropna(subset=["^N225", "^KS11", "^TWII"])
out["sox_down3_history"] = dict(n=int(len(sx)), n225_median=r2(sx["^N225"].median()), kospi_median=r2(sx["^KS11"].median()),
                                twii_median=r2(sx["^TWII"].median()),
                                n225_better_than_both=int(((sx["^N225"] > sx["^KS11"]) & (sx["^N225"] > sx["^TWII"])).sum()),
                                n225_ge_today=int((sx["^N225"] >= RA.loc[ASOF, "^N225"]).sum()),
                                gap_vs_avg_kr_tw_today=r2(RA.loc[ASOF, "^N225"] - (RA.loc[ASOF, "^KS11"] + RA.loc[ASOF, "^TWII"]) / 2),
                                gap_hist_median=r2((sx["^N225"] - (sx["^KS11"] + sx["^TWII"]) / 2).median()),
                                gap_hist_n_ge_today=int(((sx["^N225"] - (sx["^KS11"] + sx["^TWII"]) / 2) >= RA.loc[ASOF, "^N225"] - (RA.loc[ASOF, "^KS11"] + RA.loc[ASOF, "^TWII"]) / 2).sum()))
w = RA.iloc[-61:-1]
out["corr60_with_n225"] = {c: r2(w[c].corr(w["^N225"])) for c in asia if c != "^N225"}
out["asia_today"] = [dict(t=c, name=idx[c], d1=r2(RA[c].get(ASOF)), prev=r2(RA[c].get(PREV)), sigma=snap[c]["sigma"], d21=snap[c]["d21"]) for c in asia]
out["fx_today"] = {t: snap[t] for t in ["JPY=X", "KRW=X", "TWD=X", "INR=X", "IDR=X", "CNY=X", "AUDUSD=X"] if t in snap}

# ---------- 2. Index vs breadth: Nikkei 225 constituents (prices_jp), equal-weight, NT
cons = [c for c in jpc.columns if c.endswith(".T") and not c.startswith("16") and c not in ("1306.T", "1321.T")]
R = jpc[cons].pct_change() * 100
today = R.loc[ASOF].dropna()
flat = today[today == 0].index.tolist()
out["breadth"] = dict(n=int(len(today)), up=int((today > 0).sum()), down=int((today < 0).sum()), flat=int((today == 0).sum()), flat_names=flat,
                      ew_mean=r2(today.mean()), median=r2(today.median()))
ew = R[R.index >= START].mean(axis=1)
n225r = px["^N225"].pct_change() * 100
B = pd.DataFrame(dict(ew=ew, n=n225r, up=(R[R.index >= START] > 0).sum(axis=1) / R[R.index >= START].notna().sum(axis=1) * 100)).dropna()
sim = B[(B.n <= -0.5) & (B.n >= -1.2) & (B.index < ASOF)]
out["breadth_hist_similar_down_days"] = dict(n=int(len(sim)), up_share_median=r2(sim.up.median()), ew_minus_n225_median=r2((sim.ew - sim.n).median()),
                                             today_up_share=r2(B.up.iloc[-1]), today_ew_minus_n225=r2(B.ew.iloc[-1] - B.n.iloc[-1]),
                                             n_up_share_ge_today=int((sim.up >= B.up.iloc[-1]).sum()))
# price-weighted contribution estimate (relative): price change in yen for top movers
pchg = (jpc[cons].loc[ASOF] - jpc[cons].loc[PREV]).dropna()
out["yen_move_top_down"] = [[c, names.get(c.replace(".T", "") + "0", {}).get("name", c), r2(pchg[c]), r2(today.get(c))] for c in pchg.sort_values().index[:8]]
out["yen_move_top_up"] = [[c, names.get(c.replace(".T", "") + "0", {}).get("name", c), r2(pchg[c]), r2(today.get(c))] for c in pchg.sort_values().index[-8:][::-1]]
out["pct_top_up"] = [[c, names.get(c.replace(".T", "") + "0", {}).get("name", c), r2(today[c])] for c in today.sort_values().index[-10:][::-1]]
out["pct_top_down"] = [[c, names.get(c.replace(".T", "") + "0", {}).get("name", c), r2(today[c])] for c in today.sort_values().index[:10]]
# reported contributions
chg = float(px["^N225"].loc[ASOF] - px["^N225"].loc[PREV])
out["contrib"] = dict(n225_chg=r2(chg), advantest_reported=185.0, top5_down_reported=286.0, top5_up_reported=39.0,
                      advantest_share=r2(185.0 / -chg * 100), top5_share=r2(286.0 / -chg * 100))
topix = {"2026-12-14": 3815.36, "2026-12-15": 3785.84}
n225 = px["^N225"]
out["nt"] = dict(today=round(float(n225.loc[ASOF]) / topix["2026-12-15"], 3), prev=round(float(n225.loc[PREV]) / topix["2026-12-14"], 3),
                 topix_d1=r2((topix["2026-12-15"] / topix["2026-12-14"] - 1) * 100))
# CME
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_prev_us_close=r2(nkd.loc[PREV]), cash_prev=r2(n225.loc[PREV]), gap=r2(nkd.loc[PREV] - n225.loc[PREV]),
                  gap_pct=r2((nkd.loc[PREV] / n225.loc[PREV] - 1) * 100), close=r2(n225.loc[ASOF]), close_vs_cme=r2(n225.loc[ASOF] - nkd.loc[PREV]),
                  n225_open=r2(op["^N225"].loc[ASOF]), n225_high=r2(hi["^N225"].loc[ASOF]), n225_low=r2(lo["^N225"].loc[ASOF]),
                  cme_now=r2(nkd.iloc[-1]), cme_now_date=str(nkd.index[-1].date()))
N = pd.DataFrame(dict(n=n225, c=nkd)).dropna()
N["c_prev"] = N.c.shift(1); N["n_prev"] = N.n.shift(1)
N = N[N.index >= START].dropna()
N["gap"] = (N.c_prev / N.n_prev - 1) * 100
N["ret"] = (N.n / N.n_prev - 1) * 100
N["follow"] = N.ret - N.gap
g = N[(N.gap <= -0.4) & (N.index < ASOF)]
out["cme_gap_down_history"] = dict(n=int(len(g)), median_follow=r2(g.follow.median()), close_below_cme=int((g.follow < 0).sum()),
                                   today_gap=r2(N.gap.iloc[-1]), today_ret=r2(N.ret.iloc[-1]), today_follow=r2(N.follow.iloc[-1]),
                                   n_follow_le_today=int((g.follow <= N.follow.iloc[-1]).sum()))
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    pcl = float(b[dd == PREV].close.iloc[-1])
    bd = b[dd == ASOF]
    path = [[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pcl - 1) * 100), r2((r.high / pcl - 1) * 100),
             r2((r.close / pcl - 1) * 100), int(r.volume)] for i, r in bd.iterrows()]
    am = [p for p in path if p[0] < "12:00"]
    pm = [p for p in path if p[0] >= "12:00"]
    v = b.groupby(dd).volume.sum()
    x = b[loc.hour >= 10].groupby(dd[loc.hour >= 10]).volume.sum()
    bars[t] = dict(path=path, am_close=am[-1][3], pm_low=min(p[1] for p in pm), close_last=path[-1][3],
                   vol_ex9_vs_20d_median=r2(x.iloc[-1] / x.iloc[-21:-1].median()))
out["bars"] = bars

# ---------- 3. Banks: TOPIX-17 bank ETF (1631), megabanks, vs JGB ETF (2510) and US banks
sect = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品", "1622.T": "自動車・輸送機",
        "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス", "1627.T": "電力・ガス", "1628.T": "運輸・物流",
        "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行", "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
SR = jpc[list(sect)].pct_change() * 100
srt = SR.loc[ASOF].sort_values()
out["sectors_today"] = [[t, sect[t], r2(v), r2(SR.loc[PREV, t])] for t, v in srt.items()]
bank_names = {"8306.T": "三菱UFJ", "8316.T": "三井住友FG", "8411.T": "みずほFG", "8308.T": "りそなHD", "8309.T": "三井住友トラスト", "7186.T": "横浜FG", "8331.T": "千葉銀"}
bk = {}
for t, nm in bank_names.items():
    if t not in jpc:
        continue
    s = jpc[t].dropna()
    s3 = s[s.index >= START]
    hi_d = s3.idxmax()
    lows = s3[s3.index < ASOF]
    # last date with a close at or below today's
    below = lows[lows <= s.iloc[-1]]
    bk[t] = dict(name=nm, d1=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100), d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100),
                 from_high=r2((s.iloc[-1] / s3.max() - 1) * 100), high_date=str(hi_d.date()),
                 last_time_this_low=str(below.index[-1].date()) if len(below) else None)
out["banks"] = bk
sb = jpc["1631.T"].dropna()
sb3 = sb[sb.index >= START]
out["bank_etf"] = dict(d1=r2((sb.iloc[-1] / sb.iloc[-2] - 1) * 100), d5=r2((sb.iloc[-1] / sb.iloc[-6] - 1) * 100), d21=r2((sb.iloc[-1] / sb.iloc[-22] - 1) * 100),
                       from_high=r2((sb.iloc[-1] / sb3.max() - 1) * 100), high_date=str(sb3.idxmax().date()))
# bank ETF vs JGB ETF (2510 up = yields down): rolling 60d correlation of daily returns
jgb = px["2510.T"].pct_change() * 100
BJ = pd.DataFrame(dict(b=SR["1631.T"], j=jgb, n=n225r)).dropna()
BJ = BJ[BJ.index >= START]
out["bank_vs_jgb"] = dict(corr60=r2(BJ.iloc[-60:].b.corr(BJ.iloc[-60:].j)), corr_3y=r2(BJ.b.corr(BJ.j)), jgb_etf_today=r2(jgb.loc[ASOF]),
                          jgb_etf_sigma=snap["2510.T"]["sigma"], bank_minus_n225_today=r2(BJ.b.iloc[-1] - BJ.n.iloc[-1]))
# bank underperformance vs Nikkei over 21 days and its percentile
rel = (sb / px["^N225"].reindex(sb.index)).dropna()
rel21 = (rel / rel.shift(21) - 1) * 100
rel21 = rel21[rel21.index >= START].dropna()
out["bank_rel21"] = dict(today=r2(rel21.iloc[-1]), pct=r2((rel21 < rel21.iloc[-1]).mean() * 100), n=int(len(rel21)))
# US banks prior session
out["us_banks_prev"] = {t: snap[t] for t in ["KRE", "XLF"] if t in snap}

# ---------- 4. Defensive vs cyclical rotation: sector ETF dispersion; value (1489) vs growth (2516)
defensive = ["1617.T", "1621.T", "1627.T", "1630.T", "1626.T"]
cyclical = ["1618.T", "1620.T", "1622.T", "1623.T", "1624.T", "1625.T", "1629.T", "1631.T", "1632.T"]
D_ = SR[defensive].mean(axis=1) - SR[cyclical].mean(axis=1)
D3 = D_[D_.index >= START].dropna()
out["def_minus_cyc"] = dict(today=r2(D3.iloc[-1]), sigma=r2(D3.iloc[-1] / D3.iloc[-251:-1].std()), n_ge_today=int((D3.iloc[:-1] >= D3.iloc[-1]).sum()),
                            n=int(len(D3) - 1), prev=r2(D3.iloc[-2]), d5_sum=r2(D3.iloc[-5:].sum()))
out["etfs_today"] = {t: snap[t] for t in ["1489.T", "2516.T", "1343.T", "2510.T", "1545.T", "3350.T"] if t in snap}

# ---------- 5. Korea / Taiwan chip names, Oracle after-hours not reflected; NQ futures at fetch
out["us_prev"] = {t: snap[t] for t in ["NVDA", "^SOX", "MU", "ORCL", "TSM", "^GSPC", "^NDX", "NQ=F", "ES=F", "^TNX", "^VIX", "NKD=F"] if t in snap}
kt = {}
for t in ["^KS11", "^TWII", "000660.KS", "005930.KS", "2330.TW"]:
    s = px[t].dropna()
    s3 = s[s.index >= START]
    kt[t] = dict(name=idx[t], from_high=r2((s.iloc[-1] / s3.max() - 1) * 100), high_date=str(s3.idxmax().date()), d21=snap[t]["d21"],
                 low_since=str(s3[s3 <= s.iloc[-1]].index[-2].date()) if (s3 <= s.iloc[-1]).sum() > 1 else None)
out["kr_tw_levels"] = kt
for t in ["^N225"]:
    s = px[t].dropna(); s3 = s[s.index >= START]
    out["n225_level"] = dict(from_high=r2((s.iloc[-1] / s3.max() - 1) * 100), high_date=str(s3.idxmax().date()), d21=snap[t]["d21"])

# ---------- 6. Margin: 12/14 application buy-balance changes, past days breadth
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())[-8:]
hist = []
for i in range(1, len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    hist.append([str(pd.Timestamp(dates[i]).date()), int((x > y).sum()), int((x < y).sum()), r2(n225r.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = hist
mg = {}
for code, nm in [("285A", "キオクシア"), ("6857", "アドバンテスト"), ("8035", "東京エレクトロン"), ("9984", "ソフトバンクG"), ("8306", "三菱UFJ"),
                 ("8316", "三井住友FG"), ("8411", "みずほFG"), ("9983", "ファーストリテ"), ("5803", "フジクラ"), ("7974", "任天堂")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    if len(xx) < 6:
        continue
    mg[code] = dict(name=nm, last_date=str(xx.index[-1].date()), chg_1d=r2((xx.iloc[-1] / xx.iloc[-2] - 1) * 100),
                    chg_5d=r2((xx.iloc[-1] / xx.iloc[-6] - 1) * 100), chg_all=r2((xx.iloc[-1] / xx.iloc[0] - 1) * 100), first=str(xx.index[0].date()))
out["margin_stock"] = mg
mw = pd.read_parquet(D + "margin_weekly.parquet")
out["margin_weekly_tail"] = json.loads(mw.tail(3).to_json(orient="records", date_format="iso"))

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
