"""Japan & Asia edition 2026-12-16: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-16 09:45 UTC, after the Asian closes except India)
and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + TOPIX-17 sector ETFs; includes 12/15 and 12/16).
The daily.parquet of this run lacks the 12/15 rows for most Asian indices and the US 12/15 session (only futures/FX/some JP names have 12/15).
Missing 12/15 closes of Asian indices are filled from the previous edition's analysis (insights/data/analysis/asia_2026-12-15.json, same source,
fetched 12/15 10:11 UTC); the US 12/15 session is taken from the 60-minute bars of SPY/QQQ/SMH (last bar close vs 12/14 daily close).
Reported values (TOPIX, contributions, breadth of the whole Prime market, Korea flows, Trump/Xi, Nvidia) are cited in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-16")
PREV = pd.Timestamp("2026-12-15")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-16.json"
out = {"patched_prev_closes": {}}

daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
prev_an = json.load(open("insights/data/analysis/asia_2026-12-15.json"))
if PREV not in px.index:
    px.loc[PREV] = np.nan
    px = px.sort_index()
for t, v in prev_an["snapshot"].items():
    if v.get("date") == "2026-12-15" and t in px and np.isnan(px.at[PREV, t]) and not np.isnan(px.at[ASOF, t] if ASOF in px.index else np.nan):
        px.at[PREV, t] = v["close"]
        out["patched_prev_closes"][t] = v["close"]

intr = pd.read_parquet(D + "intraday_60m.parquet")
intr["date"] = pd.to_datetime(intr["date"], utc=True)
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jp["date"] = pd.to_datetime(jp["date"])
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
jpl = jp.pivot_table(index="date", columns="ticker", values="low")
jph = jp.pivot_table(index="date", columns="ticker", values="high")
jpo = jp.pivot_table(index="date", columns="ticker", values="open")
out["prices_jp_last_date"] = str(jpc.index.max().date())
names = json.load(open(D + "jp_names.json"))


def nm(c):
    return names.get(c.replace(".T", "") + "0", {}).get("name", c)


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "BTC-USD": "ビットコイン",
       "GC=F": "金先物", "CL=F": "WTI原油先物"}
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
                   open_pct=r2((oo / prev - 1) * 100), high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   rebound_from_low_pt=r2((s.iloc[-1] / ll - 1) * 100) if ll == ll else None,
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap

# ---------- US 12/15 session from 60m bars (daily rows for US 12/15 are missing in this run)
us = {}
for t in ["SPY", "QQQ", "SMH"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    b = b[b.index.tz_convert("America/New_York").normalize().tz_localize(None) == PREV]
    if len(b):
        pc = float(px[t].loc[pd.Timestamp("2026-12-14")])
        us[t] = dict(last_bar=str(b.index[-1]), last=r2(b.close.iloc[-1]), prev_close=r2(pc), d1=r2((b.close.iloc[-1] / pc - 1) * 100),
                     low_pct=r2((b.low.min() / pc - 1) * 100))
out["us_1215_from_bars"] = us
fut = {}
for t in ["NQ=F", "ES=F", "NKD=F"]:
    s = px[t].dropna()
    fut[t] = dict(d1215=str(s.index[-2].date()), v1215=r2(s.iloc[-2]), v1214=r2(s.iloc[-3]), now=r2(s.iloc[-1]),
                  chg_1215=r2((s.iloc[-2] / s.iloc[-3] - 1) * 100), chg_now_vs_1215=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100))
out["futures"] = fut

# ---------- 1. Intraday V across Asia: low vs close; how rare (since 2023-09)
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^STI", "^JKSE", "^KLSE", "^AXJO"]
vhist = {}
for t in asia:
    c = px[t].dropna()
    pc = c.shift(1)
    l = lo[t].reindex(c.index)
    F = pd.DataFrame(dict(low=(l / pc - 1) * 100, ret=(c / pc - 1) * 100)).dropna()
    F = F[(F.index >= START)]
    F["rebound"] = F.ret - F.low
    hist = F[F.index < ASOF]
    hist = hist[hist.low > -15]  # guard against bad lows
    today = F.loc[ASOF] if ASOF in F.index else None
    if today is None:
        continue
    vhist[t] = dict(name=idx[t], low=r2(today.low), close=r2(today.ret), rebound_pt=r2(today.rebound), n_days=int(len(hist)),
                    n_rebound_ge_today=int((hist.rebound >= today.rebound).sum()),
                    n_low_le_m2_and_close_ge_m05=int(((hist.low <= -2) & (hist.ret >= -0.5)).sum()),
                    last_similar=[str(d.date()) for d in hist[(hist.rebound >= today.rebound)].index[-3:]])
out["v_reversal"] = vhist
# Days where >=3 of N225/KOSPI/TAIEX/HSI rebounded >=1.5pt from the low, and next-day returns
R = {}
for t in ["^N225", "^KS11", "^TWII", "^HSI"]:
    c = px[t].dropna()
    pc = c.shift(1)
    R[t] = ((c / lo[t].reindex(c.index) - 1) * 100)
RB = pd.DataFrame(R)
RB = RB[(RB.index >= START)]
nxt = (px["^N225"].dropna().pct_change() * 100).shift(-1)
multi = RB[(RB >= 1.5).sum(axis=1) >= 3]
multi = multi[multi.index < ASOF]
out["multi_v_days"] = dict(n=int(len(multi)), dates=[str(d.date()) for d in multi.index[-6:]],
                           n225_next_median=r2(nxt.reindex(multi.index).median()), n225_next_up=int((nxt.reindex(multi.index) > 0).sum()),
                           today_rebounds={t: r2(RB.loc[ASOF, t]) for t in RB.columns})

# 60-minute bars: where did the turn happen (JST)
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    pcl = float(b[dd == PREV].close.iloc[-1])
    bd = b[dd == ASOF]
    path = [[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.open / pcl - 1) * 100), r2((r.low / pcl - 1) * 100), r2((r.high / pcl - 1) * 100),
             r2((r.close / pcl - 1) * 100), int(r.volume)] for i, r in bd.iterrows()]
    am = [p for p in path if p[0] < "12:00"]
    pm = [p for p in path if p[0] >= "12:00"]
    v = b.groupby(dd).volume.sum()
    bars[t] = dict(path=path, am_close=am[-1][4], pm_open=pm[0][1], lunch_gap_pt=r2(pm[0][1] - am[-1][4]), am_low=min(p[2] for p in am),
                   pm_high=max(p[3] for p in pm), close_last=path[-1][4], vol_vs_20d_median=r2(v.iloc[-1] / v.iloc[-21:-1].median()))
    # how often lunch gap >= today (history of 60m bars)
    gaps = []
    for d in sorted(set(dd)):
        x = b[dd == d]
        lx = x.index.tz_convert("Asia/Tokyo")
        a = x[lx.hour < 12]
        p = x[lx.hour >= 12]
        if len(a) and len(p):
            gaps.append((d, (p.open.iloc[0] / a.close.iloc[-1] - 1) * 100))
    g = pd.Series(dict(gaps))
    bars[t]["lunch_gap_hist"] = dict(n=int(len(g) - 1), n_ge_today=int((g.iloc[:-1] >= g.iloc[-1]).sum()), first=str(g.index[0].date()),
                                     max_before=r2(g.iloc[:-1].max()), max_before_date=str(g.iloc[:-1].idxmax().date()))
out["bars"] = bars

# ---------- 2. Nikkei vs breadth: constituents, equal-weight; NT (TOPIX reported)
cons = [c for c in jpc.columns if c.endswith(".T") and not c.startswith("16") and c not in ("1306.T", "1321.T")]
RJ = jpc[cons].pct_change() * 100
today = RJ.loc[ASOF].dropna()
out["breadth"] = dict(n=int(len(today)), up=int((today > 0).sum()), down=int((today < 0).sum()), flat=int((today == 0).sum()),
                      ew_mean=r2(today.mean()), median=r2(today.median()))
low_today = (jpl[cons].loc[ASOF] / jpc[cons].loc[PREV] - 1) * 100
out["breadth"]["ew_low_mean"] = r2(low_today.mean())
out["breadth"]["ew_rebound_from_low"] = r2((today - low_today.reindex(today.index)).mean())
n225r = px["^N225"].dropna().pct_change() * 100
ew = RJ[RJ.index >= START].mean(axis=1)
B = pd.DataFrame(dict(ew=ew, n=n225r)).dropna()
B["gap"] = B.n - B.ew
out["n225_minus_ew"] = dict(today=r2(B.gap.loc[ASOF]), sigma=r2(B.gap.loc[ASOF] / B.gap.iloc[-251:-1].std()),
                            n_ge_today=int((B.gap.iloc[:-1] >= B.gap.loc[ASOF]).sum()), n=int(len(B) - 1),
                            last_ge=[str(d.date()) for d in B[B.gap >= B.gap.loc[ASOF]].index[-4:-1]])
pchg = (jpc[cons].loc[ASOF] - jpc[cons].loc[PREV]).dropna()
out["yen_move_top_down"] = [[c, nm(c), r2(pchg[c]), r2(today.get(c))] for c in pchg.sort_values().index[:8]]
out["yen_move_top_up"] = [[c, nm(c), r2(pchg[c]), r2(today.get(c))] for c in pchg.sort_values().index[-8:][::-1]]
out["pct_top_up"] = [[c, nm(c), r2(today[c])] for c in today.sort_values().index[-10:][::-1]]
out["pct_top_down"] = [[c, nm(c), r2(today[c])] for c in today.sort_values().index[:10]]
ai = {"9984.T": "ソフトバンクG", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "285A.T": "キオクシア", "4062.T": "イビデン", "6920.T": "レーザーテック",
      "6146.T": "ディスコ", "5803.T": "フジクラ", "6762.T": "TDK", "9983.T": "ファーストリテ", "9766.T": "コナミG", "4063.T": "信越化学", "7735.T": "SCREEN",
      "6758.T": "ソニーG", "7203.T": "トヨタ", "8306.T": "三菱UFJ", "8316.T": "三井住友FG", "8411.T": "みずほFG"}
out["names_today"] = {c: dict(name=n_, d1=r2(today.get(c)), low=r2(low_today.get(c)),
                              rebound=r2(today.get(c) - low_today.get(c)) if c in today and c in low_today else None) for c, n_ in ai.items() if c in jpc}
topix = {"2026-12-15": 3785.84, "2026-12-16": 3748.34}
out["nt"] = dict(today=round(float(px["^N225"].loc[ASOF]) / topix["2026-12-16"], 3), prev=round(float(px["^N225"].loc[PREV]) / topix["2026-12-15"], 3),
                 topix_d1=r2((topix["2026-12-16"] / topix["2026-12-15"] - 1) * 100))
# NT proxy history using 1306 ETF (TOPIX ETF) daily: N225 return minus 1306 return
t1306 = jpc["1306.T"].dropna() if "1306.T" in jpc else px["1306.T"].dropna()
NT = pd.DataFrame(dict(n=n225r, t=t1306.pct_change() * 100)).dropna()
NT = NT[NT.index >= START]
NT["d"] = NT.n - NT.t
out["nt_proxy_hist"] = dict(today_n_minus_1306=r2(NT.d.loc[ASOF]), n_ge_today=int((NT.d.iloc[:-1] >= NT.d.loc[ASOF]).sum()), n=int(len(NT) - 1),
                            n_ge_today_when_n225_down=int(((NT.d.iloc[:-1] >= NT.d.loc[ASOF]) & (NT.n.iloc[:-1] < 0)).sum()),
                            etf1306_d1=r2(NT.t.loc[ASOF]))

# ---------- 3. Sectors: TOPIX-17 ETFs, rate-sensitive vs others; growth vs value
sect = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品", "1622.T": "自動車・輸送機",
        "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス", "1627.T": "電力・ガス", "1628.T": "運輸・物流",
        "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行", "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
SR = jpc[list(sect)].pct_change() * 100
srt = SR.loc[ASOF].sort_values()
lows = (jpl[list(sect)].loc[ASOF] / jpc[list(sect)].loc[PREV] - 1) * 100
out["sectors_today"] = [[t, sect[t], r2(v), r2(lows[t]), r2(v - lows[t]), r2(SR.loc[PREV, t])] for t, v in srt.items()]
out["sector_dispersion"] = dict(today=r2(SR.loc[ASOF].std()), median_3y=r2(SR[SR.index >= START].std(axis=1).median()),
                                pct=r2((SR[SR.index >= START].std(axis=1) < SR.loc[ASOF].std()).mean() * 100))
out["etfs_today"] = {t: snap[t] for t in ["1489.T", "2516.T", "1343.T", "2510.T", "1545.T"] if t in snap}
bk = {}
for t, n_ in {"8306.T": "三菱UFJ", "8316.T": "三井住友FG", "8411.T": "みずほFG", "1631.T": "銀行ETF"}.items():
    s = jpc[t].dropna()
    s3 = s[s.index >= START]
    bk[t] = dict(name=n_, d1=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100), d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), from_high=r2((s.iloc[-1] / s3.max() - 1) * 100))
out["banks"] = bk

# ---------- 4. Asia cross-section and FX
out["asia_today"] = [dict(t=c, name=idx[c], d1=snap[c]["d1"], low=snap[c]["low_pct"], sigma=snap[c]["sigma"], d21=snap[c]["d21"]) for c in asia if c in snap]
out["fx_today"] = {t: snap.get(t) for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "AUDUSD=X", "INR=X", "IDR=X"]}
# KRW / CNY 12/15 rows look stale (12/15 equals 12/14 for KRW and CNY): flag
fxs = {}
for t in ["KRW=X", "CNY=X", "JPY=X", "AUDUSD=X", "TWD=X"]:
    s = px[t].dropna().iloc[-4:]
    fxs[t] = [[str(i.date()), r2(v) if t != "AUDUSD=X" else round(float(v), 4)] for i, v in s.items()]
out["fx_last4"] = fxs
a = px["AUDUSD=X"].dropna()
a3 = a[a.index >= START]
out["aud_low"] = dict(now=round(float(a.iloc[-1]), 4), last_lower=str(a3[a3 <= a.iloc[-1]].index[-2].date()) if (a3 <= a.iloc[-1]).sum() > 1 else None)
j = px["JPY=X"].dropna()
j3 = j[j.index >= START]
out["usdjpy"] = dict(now=r2(j.iloc[-1]), max_3y=r2(j3.max()), max_date=str(j3.idxmax().date()), last_higher=str(j3[j3 >= j.iloc[-1]].index[-2].date()) if (j3 >= j.iloc[-1]).sum() > 1 else None)
h = px["^HSI"].dropna()
h3 = h[h.index >= pd.Timestamp("2026-01-01")]
out["hsi_ytd"] = dict(low_today=r2(lo["^HSI"].loc[ASOF]), min_close_2026=r2(h3.min()), min_close_date=str(h3.idxmin().date()),
                      min_low_2026_before=r2(lo["^HSI"][(lo.index >= "2026-01-01") & (lo.index < ASOF)].min()))
tw = px["^TWII"].dropna()
out["twii_check"] = dict(open=r2(op["^TWII"].loc[ASOF]), low=r2(lo["^TWII"].loc[ASOF]), high=r2(hi["^TWII"].loc[ASOF]), close=r2(tw.loc[ASOF]))

# ---------- 5. CME futures vs cash
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_1215=r2(nkd.loc[PREV]), cash_1215=r2(px["^N225"].loc[PREV]), gap_pct=r2((nkd.loc[PREV] / px["^N225"].loc[PREV] - 1) * 100),
                  open=r2(op["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]), close=r2(px["^N225"].loc[ASOF]),
                  cme_now=r2(nkd.iloc[-1]), cme_now_vs_close=r2(nkd.iloc[-1] - px["^N225"].loc[ASOF]),
                  cme_now_vs_close_pct=r2((nkd.iloc[-1] / px["^N225"].loc[ASOF] - 1) * 100))

# ---------- 6. Margin (12/15 application): buy-balance breadth, names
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
for code, n_ in [("285A", "キオクシア"), ("6857", "アドバンテスト"), ("8035", "東京エレクトロン"), ("9984", "ソフトバンクG"), ("8306", "三菱UFJ"),
                 ("8316", "三井住友FG"), ("8411", "みずほFG"), ("9983", "ファーストリテ"), ("5803", "フジクラ"), ("7974", "任天堂")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    if len(xx) < 6:
        continue
    mg[code] = dict(name=n_, last_date=str(xx.index[-1].date()), chg_1d=r2((xx.iloc[-1] / xx.iloc[-2] - 1) * 100),
                    chg_5d=r2((xx.iloc[-1] / xx.iloc[-6] - 1) * 100))
out["margin_stock"] = mg

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
