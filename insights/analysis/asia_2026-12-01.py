"""Japan & Asia edition 2026-12-01: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-01 09:55 UTC, Yahoo Finance / JPX), daily-review/data/prices_jp.parquet
(constituents to 2026-11-30 only). Reported values (TOPIX close, breadth, contributions, KOSPI flows, HK sub-indices,
JGB yield) are hard-coded with sources noted in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-01")
PREV = pd.Timestamp("2026-11-30")
out = {}
daily = pd.read_parquet(D + "daily.parquet")
px = daily.pivot_table(index="date", columns="ticker", values="close")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
op = daily.pivot_table(index="date", columns="ticker", values="open")
vol = daily.pivot_table(index="date", columns="ticker", values="volume")
intr = pd.read_parquet(D + "intraday_60m.parquet")
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jpc = jp.pivot_table(index="date", columns="ticker", values="close")


def ret(s):
    return s.dropna().pct_change() * 100


def fwd(s, dt, k):
    s = s.dropna()
    i = s.index.get_loc(dt)
    return round(float((s.iloc[i + k] / s.iloc[i] - 1) * 100), 2) if i + k < len(s) else None


# ---------- 0. snapshot
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "シンガポールSTI", "^JKSE": "インドネシア総合", "^KLSE": "マレーシアKLCI", "^AXJO": "豪ASX200",
       "^NSEI": "インドNifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
       "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG",
       "285A.T": "キオクシア", "4062.T": "イビデン", "2516.T": "グロース250ETF", "1489.T": "日経高配当50ETF",
       "1343.T": "東証REIT ETF", "1570.T": "日経レバETF", "2510.T": "国内債券ETF", "JPY=X": "ドル円", "KRW=X": "ドルウォン",
       "TWD=X": "ドル台湾ドル", "ZW=F": "小麦先物", "ZC=F": "トウモロコシ先物", "CT=F": "綿花先物", "HG=F": "銅先物",
       "SI=F": "銀先物", "BZ=F": "ブレント", "CL=F": "WTI", "^VIX": "VIX"}
snap = {}
for t, nm in idx.items():
    s = px[t].dropna()
    if s.index[-1] != ASOF:
        print("skip", t)
        continue
    r = ret(s).dropna()
    r = r[r.index >= "2000-01-01"]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    prev = float(s.iloc[-2])
    l, hh, o = lo[t].get(ASOF, np.nan), hi[t].get(ASOF, np.nan), op[t].get(ASOF, np.nan)
    snap[t] = dict(name=nm, close=round(float(s.iloc[-1]), 2), d1=round(cur, 2), prev_d1=round(float(r.iloc[-2]), 2),
                   sigma=round(cur / sd, 2), since=str(h.index[0].date()),
                   n_as_big=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()),
                   open_pct=round((o / prev - 1) * 100, 2), low_pct=round((l / prev - 1) * 100, 2),
                   high_pct=round((hh / prev - 1) * 100, 2), d4=round(float((s.iloc[-1] / s.iloc[-5] - 1) * 100), 2))
out["indices"] = snap

# ---------- 1. Breadth broadened: TOPIX > Nikkei, growth up (reported breadth)
topix = {"2026-11-30": 3878.66, "2026-12-01": 3905.01}  # reported (Reuters / kobekeizai)
tp_d = (topix["2026-12-01"] / topix["2026-11-30"] - 1) * 100
nk = px["^N225"].dropna()
out["nt"] = dict(topix_d=round(tp_d, 2), nk_d=snap["^N225"]["d1"], gap_pt=round(snap["^N225"]["d1"] - tp_d, 2),
                 nt=round(float(nk.iloc[-1]) / topix["2026-12-01"], 3), nt_prev=round(float(nk.iloc[-2]) / topix["2026-11-30"], 3))
out["breadth_reported"] = {"2026-12-01": dict(adv=1033, dec=467, unch=52, adv_share=round(1033 / 1552 * 100, 1)),
                           "2026-11-30": dict(adv=731, dec=776, unch=44, adv_share=round(731 / 1551 * 100, 1))}
# 60m bars vs previous close
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    pc = float(jpc[t].dropna().loc[PREV])
    bd = b[b.index.tz_convert("Asia/Tokyo").normalize().tz_localize(None) == ASOF]
    bars[t] = dict(prev_close=pc, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), round((float(r.close) / pc - 1) * 100, 2),
                                         int(r.volume)] for i, r in bd.iterrows()],
                   low=round((float(bd.low.min()) / pc - 1) * 100, 2))
out["bars_60m"] = bars
# history: day after a Nikkei>=+2% day where Nikkei ETF beat TOPIX ETF by >=0.5pt; next day TOPIX ETF beat Nikkei ETF?
g = pd.DataFrame({"n": ret(jpc["1321.T"]), "t": ret(jpc["1306.T"])}).dropna()
g["gap"] = g.n - g.t
ev = g[(g.n >= 2) & (g.gap >= 0.5)].index
nxt = [g.index[g.index.get_loc(d) + 1] for d in ev if g.index.get_loc(d) + 1 < len(g)]
out["after_nk_led_up"] = dict(n=len(nxt), next_topix_beats=int(sum(g.loc[d, "gap"] < 0 for d in nxt)),
                              next_gap_median=round(float(g.loc[nxt, "gap"].median()), 2), period=f"{g.index[0].date()}〜{g.index[-1].date()}")
gr = ret(px["2516.T"]).dropna()
out["growth"] = dict(d1=round(float(gr.iloc[-1]), 2), prev=round(float(gr.iloc[-2]), 2))
out["nkd"] = dict(last=float(px["NKD=F"].dropna().iloc[-1]), vs_close=round(float(px["NKD=F"].dropna().iloc[-1] / nk.iloc[-1] - 1) * 100, 2))
out["nk_4d"] = dict(pct=snap["^N225"]["d4"], pts=round(float(nk.iloc[-1] - nk.iloc[-5]), 2))

# ---------- 2. North Asia chips: strong open, faded close
fade = {}
for t in ["^KS11", "^TWII", "000660.KS", "005930.KS", "2330.TW", "^N225", "^HSI"]:
    sn = snap[t]
    fade[t] = dict(name=sn["name"], open=sn["open_pct"], high=sn["high_pct"], close=sn["d1"],
                   giveback_pt=round(sn["high_pct"] - sn["d1"], 2))
out["fade"] = fade


def fade_hist(t, hthr, keep=0.5):
    s, h_, = px[t].dropna(), hi[t].reindex(px[t].dropna().index)
    pc = s.shift(1)
    hp = (h_ / pc - 1) * 100
    cp = (s / pc - 1) * 100
    df = pd.DataFrame({"h": hp, "c": cp}).dropna()
    df = df[(df.index >= "2000-01-01") & (df.index < ASOF)]
    ev = df[(df.h >= hthr) & (df.c <= df.h * keep) & (df.c > 0)]
    n1 = [fwd(s, d, 1) for d in ev.index]
    n1 = [x for x in n1 if x is not None]
    n5 = [x for x in [fwd(s, d, 5) for d in ev.index] if x is not None]
    return dict(n=int(len(ev)), n_2026=int((ev.index >= "2026-01-01").sum()), next_med=round(float(np.median(n1)), 2),
                next_up=int(sum(x > 0 for x in n1)), d5_med=round(float(np.median(n5)), 2),
                recent=[[str(d.date()), round(float(x.h), 2), round(float(x.c), 2), fwd(s, d, 1), fwd(s, d, 5)] for d, x in ev.iloc[-6:].iterrows()])


out["kospi_fade_hist"] = fade_hist("^KS11", 3.0)
out["twii_fade_hist"] = fade_hist("^TWII", 2.5)
# KOSPI 4-day and vs 11/19
ks = px["^KS11"].dropna()
out["kospi_4d"] = snap["^KS11"]["d4"]
out["kospi_vs_1119"] = round(float(ks.iloc[-1] / ks.loc[:"2026-11-19"].iloc[-1] - 1) * 100, 2)
out["krw"] = dict(d1=snap["KRW=X"]["d1"], last=snap["KRW=X"]["close"])
# reported: KOSPI 5,284.58 (+63.41, +1.21%), intraday above 5,300; foreigners +1.0966tn KRW; KOSDAQ -0.66% 731.72;
# Nov exports $121.6bn (+100.2% y/y), chips $62.98bn (+264.9%, 51.8% share). TAIEX 41,540.04 (+420.49), intraday 42,291.20; TSMC flat.

# ---------- 3. Leadership rotation within Japan AI names
ai = ["9984.T", "4062.T", "8035.T", "6857.T", "285A.T"]
out["ai_today"] = {t: dict(name=snap[t]["name"], d1=snap[t]["d1"], prev=snap[t]["prev_d1"], d4=snap[t]["d4"], sigma=snap[t]["sigma"]) for t in ai}
rr = pd.DataFrame({t: ret(px[t]) for t in ai}).dropna()
r60 = rr.iloc[-61:-1]
out["corr60_sbg"] = {t: round(float(r60["9984.T"].corr(r60[t])), 2) for t in ai[1:]}
c = rr[(rr["9984.T"] >= 4) & (rr["8035.T"] < 0)]
out["sbg_up4_tel_down"] = dict(n=int(len(c)), n_days=int(len(rr)), since=str(rr.index[0].date()),
                               rows=[[str(d.date()), round(float(x["9984.T"]), 2), round(float(x["8035.T"]), 2)] for d, x in c.iloc[-5:].iterrows()])
vv = {}
for t in ai:
    v = vol[t].dropna()
    vv[t] = round(float(v.iloc[-1] / v.iloc[-21:-1].mean()), 2)
out["vol_vs_20d"] = vv
ant = px["ANT"].dropna()
out["anthropic"] = dict(last=round(float(ant.iloc[-1]), 2), d1=round(float(ant.pct_change().iloc[-1] * 100), 2),
                        d2=round(float((ant.iloc[-1] / ant.iloc[-3] - 1) * 100), 2), first=str(ant.index[0].date()),
                        since_first=round(float((ant.iloc[-1] / ant.iloc[0] - 1) * 100), 2), n=int(len(ant)), last_date=str(ant.index[-1].date()))
us = {}
for t in ["NVDA", "GOOGL", "ARM", "MU", "^SOX", "TSM"]:
    s = px[t].dropna()
    us[t] = dict(date=str(s.index[-1].date()), d1=round(float(s.pct_change().iloc[-1] * 100), 2))
out["us_prev"] = us
ib = px["4062.T"].dropna()
out["ibiden"] = dict(d4=snap["4062.T"]["d4"], high=snap["4062.T"]["high_pct"], close=snap["4062.T"]["close"],
                     from_1y_high=round(float(ib.iloc[-1] / ib.iloc[-252:].max() - 1) * 100, 1))

# ---------- 4. BOJ hike expectations vs yen / rates-sensitive ETFs
jy = ret(px["JPY=X"]).dropna()
out["usdjpy"] = dict(last=snap["JPY=X"]["close"], d1=snap["JPY=X"]["d1"], sigma=snap["JPY=X"]["sigma"],
                     max_252=round(float(px["JPY=X"].dropna().iloc[-252:].max()), 3),
                     d5=round(float((px["JPY=X"].dropna().iloc[-1] / px["JPY=X"].dropna().iloc[-6] - 1) * 100), 2))
sty = {}
for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1570.T"]:
    sty[t] = dict(name=snap[t]["name"], d1=snap[t]["d1"], sigma=snap[t]["sigma"])
out["style"] = sty
# sector ETFs to 11/30 only: banks / utilities / insurance-like 1-month
sec = {"1631.T": "銀行", "1632.T": "金融(除く銀行)", "1627.T": "電力・ガス", "1625.T": "電機・精密", "1630.T": "小売"}
out["sector_1m_to_1130"] = {nm: round(float((jpc[t].dropna().iloc[-1] / jpc[t].dropna().loc[:"2026-10-30"].iloc[-1] - 1) * 100), 2)
                            for t, nm in sec.items() if t in jpc}
# reported: JGB 10y 2.645% at 11:00 (+0.005), Ueda remarks in Nagoya 11/30; utilities top sector, mining, insurance up;
# other products, retail, electric appliances down.

# ---------- 5. HK/China lag vs Korea/Taiwan
pair = pd.DataFrame({"k": ret(px["^KS11"]), "h": ret(px["^HSI"]), "t": ret(px["^TWII"])}).dropna()
pair = pair[pair.index >= "2000-01-01"]
c = pair[(pair.k >= 1) & (pair.t >= 1) & (pair.h <= -0.4)]
out["kr_tw_up_hk_down"] = dict(n=int(len(c)), n_days=int(len(pair)), n_2026=int((c.index >= "2026-01-01").sum()),
                               recent=[str(d.date()) for d in c.index[-6:]])
p60 = pair.iloc[-61:-1]
out["corr60"] = dict(kospi_hsi=round(float(p60.k.corr(p60.h)), 2), kospi_twii=round(float(p60.k.corr(p60.t)), 2))
for t in ["FXI", "KWEB", "MCHI"]:
    s = px[t].dropna()
    out.setdefault("china_etf_prev", {})[t] = dict(date=str(s.index[-1].date()), d1=round(float(s.pct_change().iloc[-1] * 100), 2))
hs = px["^HSI"].dropna()
out["hsi_from_1y_high"] = round(float(hs.iloc[-1] / hs.iloc[-252:].max() - 1) * 100, 1)
# reported: HSTECH -2.31% 3587.07; HSCEI -0.42%; red chips +1.5%; SMIC -4%+; turnover HK$204.1bn

# ---------- 6. cross asset / commodities
cr = {}
for t in ["ZW=F", "ZC=F", "CT=F", "HG=F", "SI=F", "GC=F", "BZ=F", "CL=F", "KRW=X", "TWD=X", "INR=X", "^VIX", "ES=F", "NQ=F"]:
    s = px[t].dropna()
    r = ret(s).dropna()
    cr[t] = dict(last=round(float(s.iloc[-1]), 4), date=str(s.index[-1].date()), d1=round(float(r.iloc[-1]), 2),
                 d2=round(float((s.iloc[-1] / s.iloc[-3] - 1) * 100), 2), sigma=round(float(r.iloc[-1] / r.iloc[-251:-1].std()), 2))
out["cross"] = cr
zw = ret(px["ZW=F"]).dropna()
zw = zw[zw.index >= "2000-01-01"]
z2 = (px["ZW=F"].dropna() / px["ZW=F"].dropna().shift(2) - 1) * 100
out["wheat"] = dict(n_1d_ge=int((zw.iloc[:-1] >= zw.iloc[-1]).sum()),
                    n_2d_ge=int((z2[(z2.index >= "2000-01-01")].iloc[:-1] >= z2.iloc[-1]).sum()), d2=round(float(z2.iloc[-1]), 2))

# ---------- 7. Margin
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["code"], x["name"], x["close"], x["est_cost"], x["est_pnl_pct"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"]] for x in mr["top"]]
out["margin_agg"] = mr["top_agg"]
out["margin_agg_prev"] = {"edition 11/30": -16.9, "edition 11/27": -21.0}
out["to_cost"] = {x["code"]: round((x["est_cost"] / x["close"] - 1) * 100, 1) for x in mr["top"]}
out["margin_total"] = {k: v for k, v in mr["total"].items() if not k.startswith("series")}
out["individuals"] = mr["individuals"]["weeks"][:1]

json.dump(out, open("insights/data/analysis/asia_2026-12-01.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float))
