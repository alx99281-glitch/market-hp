"""Japan & Asia edition 2026-11-30: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-11-30 10:06 UTC, Yahoo Finance / JPX; manually triggered because the latest
commit was from 11/28 03:31 UTC), daily-review/data/prices_jp.parquet (to 2026-11-27 only).
Reported values (TOPIX close, breadth, contributions, KOSPI flows, TAIEX sector moves) are hard-coded with sources noted.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-11-30")
PREV = pd.Timestamp("2026-11-27")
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


def month_ret(s, start="2026-10-30"):
    s = s.dropna()
    return round(float((s.iloc[-1] / s.loc[:start].iloc[-1] - 1) * 100), 2)


# ---------- 0. snapshot
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "000300.SS": "CSI300", "^STI": "シンガポールSTI", "^JKSE": "インドネシア総合", "^KLSE": "マレーシアKLCI",
       "^SET.BK": "タイSET", "^AXJO": "豪ASX200", "^NSEI": "インドNifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC",
       "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン",
       "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン", "2516.T": "グロース250ETF",
       "1489.T": "日経高配当50ETF", "1343.T": "東証REIT ETF", "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF",
       "2558.T": "S&P500 ETF(東証)", "2510.T": "国内債券ETF", "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル",
       "BZ=F": "ブレント", "ZW=F": "小麦先物", "GC=F": "金先物", "^VIX": "VIX"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30 or s.index[-1] != ASOF:
        print("skip", t)
        continue
    r = ret(s).dropna()
    r = r[r.index >= "2000-01-01"]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    prev = float(s.iloc[-2])
    low, hig, opn = lo[t].get(ASOF, np.nan), hi[t].get(ASOF, np.nan), op[t].get(ASOF, np.nan)
    snap[t] = dict(name=nm, close=round(float(s.iloc[-1]), 2), d1=round(cur, 2), prev_d1=round(float(r.iloc[-2]), 2),
                   sigma=round(cur / sd, 2), since=str(h.index[0].date()), n_days=int(len(h)),
                   n_as_big=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()),
                   open_pct=round((opn / prev - 1) * 100, 2) if opn == opn else None,
                   low_pct=round((low / prev - 1) * 100, 2) if low == low else None,
                   high_pct=round((hig / prev - 1) * 100, 2) if hig == hig else None,
                   nov=month_ret(s), d3=round(float((s.iloc[-1] / s.iloc[-4] - 1) * 100), 2),
                   vs_1119=round(float((s.iloc[-1] / s.loc[:"2026-11-19"].iloc[-1] - 1) * 100), 2),
                   from_1y_high=round(float((s.iloc[-1] / s.iloc[-252:].max() - 1) * 100), 1))
out["indices"] = snap

# ---------- 1. Index-led: Nikkei +2.32% while prime decliners > advancers, growth ETF down
nk = px["^N225"].dropna()
topix = {"2026-11-27": 3815.20, "2026-11-30": 3878.66}   # reported (kabutan / tbladvisory)
tp_d = (topix["2026-11-30"] / topix["2026-11-27"] - 1) * 100
s0 = snap["^N225"]
out["nt"] = dict(topix_d=round(tp_d, 2), nt=round(float(nk.iloc[-1]) / topix["2026-11-30"], 3),
                 nt_prev=round(float(nk.iloc[-2]) / topix["2026-11-27"], 3), gap_pt=round(s0["d1"] - tp_d, 2))
# reported: prime adv 731 / dec 776 / unch 44 (tbladvisory); Advantest +344.12, TEL +254.35, SBG +84.55, top5 ~836 yen;
# Fast Retailing -34.79, bottom5 ~-84 yen (zaikei/Fisco); 25 of 33 sectors up; non-ferrous, electric, glass, chem top;
# pharma, land transport, real estate, pulp down (tbladvisory)
tot = 1359.64
out["breadth_reported"] = dict(adv=731, dec=776, unch=44, adv_share=round(731 / (731 + 776 + 44) * 100, 1),
                               advantest=344.12, tel=254.35, sbg=84.55, top5=836, bottom5=-84,
                               share_adv_tel=round((344.12 + 254.35) / tot * 100, 1), share_top5=round(836 / tot * 100, 1),
                               rest_ex_top5=round(tot - 836, 1))
# 3-year history from prices_jp: Nikkei ETF(1321) vs TOPIX ETF(1306) gap on days Nikkei >= +2%
g = pd.DataFrame({"n": ret(jpc["1321.T"]), "t": ret(jpc["1306.T"])}).dropna()
big = g[g.n >= 2]
out["nt_gap_hist"] = dict(n_days_nk_ge2=int(len(big)), n_gap_ge=int(((big.n - big.t) >= out["nt"]["gap_pt"]).sum()),
                          median_gap=round(float((big.n - big.t).median()), 2), period=f"{g.index[0].date()}〜{g.index[-1].date()}")
# Nikkei up >=2% while growth ETF (2516) down: history
gr = pd.DataFrame({"n": ret(px["^N225"]), "g": ret(px["2516.T"])}).dropna()
c = gr[(gr.n >= 2) & (gr.g < 0)]
out["nk_up_growth_down"] = dict(n=int(len(c)), since=str(gr.index[0].date()), n_days_nk_ge2=int((gr.n >= 2).sum()),
                                rows=[[str(d.date()), round(float(x.n), 2), round(float(x.g), 2), fwd(px["^N225"], d, 1),
                                       fwd(px["^N225"], d, 5)] for d, x in c.iterrows()])
# 60m bars
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    pc = float(jpc[t].dropna().loc[PREV])
    bd = b[b.index.tz_convert("Asia/Tokyo").normalize().tz_localize(None) == ASOF]
    bars[t] = [[str(i.tz_convert("Asia/Tokyo").strftime("%H:%M")), round((float(r.close) / pc - 1) * 100, 2),
                int(r.volume)] for i, r in bd.iterrows()]
out["bars_60m"] = bars
out["intraday_nk"] = dict(open=s0["open_pct"], low=s0["low_pct"], high=s0["high_pct"], close=s0["d1"],
                          share_after_open=round((s0["d1"] - s0["open_pct"]) / s0["d1"] * 100, 1))
nkd = px["NKD=F"].dropna()
out["nkd"] = dict(last=float(nkd.iloc[-1]), vs_close=round(float(nkd.iloc[-1] / nk.iloc[-1] - 1) * 100, 2))
# volumes of large caps vs 20d average (month-end / MSCI rebalance at the close)
vv = {}
for t in ["6857.T", "8035.T", "9984.T", "285A.T", "4062.T", "1570.T"]:
    v = vol[t].dropna()
    vv[t] = round(float(v.iloc[-1] / v.iloc[-21:-1].mean()), 2)
out["vol_vs_20d"] = vv

# ---------- 2. KOSPI +6.21%
ks = px["^KS11"].dropna()
rk = ret(ks).dropna()
rk = rk[rk.index >= "2000-01-01"]
ev = rk[(rk >= rk.iloc[-1]) & (rk.index < ASOF)]
n1 = [x for x in [fwd(ks, d, 1) for d in ev.index] if x is not None]
n5 = [x for x in [fwd(ks, d, 5) for d in ev.index] if x is not None]
out["kospi"] = dict(d1=snap["^KS11"]["d1"], sigma=snap["^KS11"]["sigma"], n_as_big=int(len(ev)),
                    n_2026=int((ev.index >= "2026-01-01").sum()), next_med=round(float(np.median(n1)), 2) if n1 else None,
                    next_up=int(sum(x > 0 for x in n1)), d5_med=round(float(np.median(n5)), 2) if n5 else None,
                    recent=[[str(d.date()), round(float(v), 2), fwd(ks, d, 1), fwd(ks, d, 5)] for d, v in ev.iloc[-8:].items()],
                    absmean_20d=round(float(rk.iloc[-20:].abs().mean()), 2), absmean_2025=round(float(rk.loc["2025"].abs().mean()), 2),
                    n_abs_ge4_2026=int((rk.loc["2026"].abs() >= 4).sum()), n_abs_ge4_2000_2025=int((rk.loc[:"2025"].abs() >= 4).sum()))
krw = ret(px["KRW=X"]).dropna()
out["krw"] = dict(d1=round(float(krw.iloc[-1]), 2), sigma=round(float(krw.iloc[-1] / krw.iloc[-251:-1].std()), 2),
                  last=round(float(px["KRW=X"].dropna().iloc[-1]), 2))
# reported: KOSPI +305.49 to 5,221.17; Samsung 191,700 (+7.04%), SK hynix 1,237,000 (+11.44%); foreigners +2.88tn KRW
# (SK hynix 1.38tn, Samsung 0.95tn), ~2.9tn in the final minutes (MoneyToday); stabilization fund expansion expectations

# ---------- 3. chips across North Asia: today, 3 days, vs pre-crash (11/19), November
chips = {}
for t in ["6857.T", "8035.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW", "^N225", "^KS11", "^TWII"]:
    sn = snap[t]
    chips[t] = dict(name=sn["name"], d1=sn["d1"], d3=sn["d3"], vs_1119=sn["vs_1119"], nov=sn["nov"], from_1y_high=sn["from_1y_high"])
out["chips"] = chips
# 3-day gain in Nikkei vs history
d3 = (nk / nk.shift(3) - 1) * 100
d3h = d3[(d3.index >= "2000-01-01") & (d3.index < ASOF)]
out["nk_3d"] = dict(d3=round(float(d3.iloc[-1]), 2), n_ge=int((d3h >= d3.iloc[-1]).sum()),
                    pts=round(float(nk.iloc[-1] - nk.iloc[-4]), 2), vs_1119_pts=round(float(nk.iloc[-1] - nk.loc["2026-11-19"]), 2))

# ---------- 4. November recap: Asia rotation (month-end)
nov = {t: snap[t]["nov"] for t in ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^BSESN", "^STI", "^JKSE",
                                   "^KLSE", "^SET.BK", "^AXJO"] if t in snap}
out["november"] = dict(sorted(nov.items(), key=lambda x: -x[1]))
asia = pd.DataFrame({t: px[t].dropna() for t in ["^NSEI", "^KS11", "^TWII", "^N225"]}).dropna()
m = asia.resample("ME").last().pct_change() * 100
m = m[m.index >= "2005-01-01"]
spread = m["^NSEI"] - m[["^KS11", "^TWII"]].mean(axis=1)
out["india_vs_krtw_month"] = dict(this=round(float(spread.iloc[-1]), 2), n_ge=int((spread.iloc[:-1] >= spread.iloc[-1]).sum()),
                                  n=int(len(spread) - 1), top=[[str(d.date())[:7], round(float(v), 2)] for d, v in spread.nlargest(5).items()])
# reported: TAIEX -4,092.28 pts in November, 2nd straight monthly loss (Focus Taiwan); foreigners sold record TWD 1.09tn in Nov (Bloomberg via secondary)

# ---------- 5. defensive vs cyclical, yen, rates
sty = {}
for t in ["2516.T", "1489.T", "1343.T", "1570.T", "2510.T", "1545.T", "2558.T"]:
    s2 = px[t].dropna()
    rr = ret(s2).dropna()
    sty[t] = dict(d1=round(float(rr.iloc[-1]), 2), sigma=round(float(rr.iloc[-1] / rr.iloc[-251:-1].std()), 2), d3=snap.get(t, {}).get("d3"))
out["style"] = sty
reit = px["1343.T"].dropna()
out["reit_low_since"] = str(reit[reit <= reit.iloc[-1]].index[-2].date()) if (reit.iloc[:-1] <= reit.iloc[-1]).any() else None
# REIT ETF down while Nikkei >= +2%: history
rr = pd.DataFrame({"n": ret(px["^N225"]), "r": ret(reit)}).dropna()
c = rr[(rr.n >= 2) & (rr.r <= -1)]
out["nk_up_reit_down"] = dict(n=int(len(c)), since=str(rr.index[0].date()), rows=[[str(d.date()), round(float(x.n), 2), round(float(x.r), 2)] for d, x in c.iloc[-6:].iterrows()])
# sector ETFs to 11/27 (prices_jp): 1-month sector performance (defensives vs cyclicals) - prices_jp ends 11/27
sec = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品",
       "1622.T": "自動車・輸送機", "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス",
       "1627.T": "電力・ガス", "1628.T": "運輸・物流", "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
       "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
out["sector_nov_to_1127"] = {nm: round(float((jpc[t].dropna().iloc[-1] / jpc[t].dropna().loc[:"2026-10-30"].iloc[-1] - 1) * 100), 2)
                             for t, nm in sec.items() if t in jpc}
jy = ret(px["JPY=X"]).dropna()
out["usdjpy"] = dict(last=round(float(px["JPY=X"].dropna().iloc[-1]), 3), d1=round(float(jy.iloc[-1]), 2),
                     max_252=round(float(px["JPY=X"].dropna().iloc[-252:].max()), 3),
                     n_days_above_159_5_252=int((px["JPY=X"].dropna().iloc[-252:] >= 159.5).sum()))

# ---------- 6. cross asset
fxo = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "CNY=X", "INR=X", "AUDUSD=X", "GC=F", "SI=F", "HG=F", "BZ=F", "CL=F", "ZW=F", "^VIX", "BTC-USD", "ES=F", "NQ=F"]:
    s2 = px[t].dropna()
    r2 = ret(s2).dropna()
    fxo[t] = dict(last=round(float(s2.iloc[-1]), 4), date=str(s2.index[-1].date()), d1=round(float(r2.iloc[-1]), 2),
                  sigma=round(float(r2.iloc[-1] / r2.iloc[-251:-1].std()), 2))
out["cross"] = fxo
zw = ret(px["ZW=F"]).dropna()
out["wheat"] = dict(d1=round(float(zw.iloc[-1]), 2), n_ge_since2000=int((zw[zw.index >= "2000-01-01"].iloc[:-1] >= zw.iloc[-1]).sum()))

# ---------- 7. Margin
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["code"], x["name"], x["close"], x["est_cost"], x["est_pnl_pct"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"]]
                     for x in mr["top"]]
out["margin_agg"] = mr["top_agg"]
out["margin_agg_prev"] = {"edition 11/27 (11/26 data, 11/27 close)": -21.0, "edition 11/26": -25.1, "edition 11/25": -28.8}
out["margin_top_buy_down_on_1127"] = [x["code"] for x in mr["top"] if x["buy_chg_1d_pct"] < 0]
out["to_cost"] = {x["code"]: round((x["est_cost"] / x["close"] - 1) * 100, 1) for x in mr["top"]}
out["margin_total"] = {k: v for k, v in mr["total"].items() if not k.startswith("series")}
out["individuals"] = mr["individuals"]["weeks"][:2]

json.dump(out, open("insights/data/analysis/asia_2026-11-30.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float))
