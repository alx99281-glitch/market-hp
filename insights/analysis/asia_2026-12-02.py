"""Japan & Asia edition 2026-12-02: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-02 10:06 UTC, Yahoo Finance / JPX), daily-review/data/prices_jp.parquet
(Nikkei 225 constituents and TOPIX-17 sector ETFs, includes 2026-12-02). Reported values (TOPIX close, breadth,
contributions, KOSPI flows, HK sub-indices, JGB yield, India close) are cited with sources in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-02")
PREV = pd.Timestamp("2026-12-01")
out = {}
daily = pd.read_parquet(D + "daily.parquet")
px = daily.pivot_table(index="date", columns="ticker", values="close")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
op = daily.pivot_table(index="date", columns="ticker", values="open")
intr = pd.read_parquet(D + "intraday_60m.parquet")
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
jpo = jp.pivot_table(index="date", columns="ticker", values="open")
jph = jp.pivot_table(index="date", columns="ticker", values="high")
uni = {u["symbol"]: u for u in json.load(open("daily-review/data/universe_current_jp.detail.json"))}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


# ---------- 0. snapshot with sigma and intraday range
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "シンガポールSTI", "^JKSE": "インドネシア総合", "^KLSE": "マレーシアKLCI", "^AXJO": "豪ASX200",
       "^NSEI": "インドNifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
       "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG",
       "285A.T": "キオクシア", "4062.T": "イビデン", "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "CL=F": "WTI", "BZ=F": "ブレント",
       "ZW=F": "小麦先物", "ZC=F": "トウモロコシ先物", "GC=F": "金先物"}
snap = {}
for t, nm in idx.items():
    s = px[t].dropna()
    if s.index[-1] != ASOF:
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= "2000-01-01"]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    prev = float(s.iloc[-2])
    snap[t] = dict(name=nm, close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]), sigma=r2(cur / sd),
                   n_as_big=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()), since=str(h.index[0].date()),
                   high_pct=r2((hi[t].get(ASOF, np.nan) / prev - 1) * 100),
                   low_pct=r2((lo[t].get(ASOF, np.nan) / prev - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["indices"] = snap

# ---------- 1. Two days in a row of "big morning gain, given back" in North Asia
def giveback(t):
    c, h = px[t].dropna(), hi[t].reindex(px[t].dropna().index)
    pc = c.shift(1)
    g = pd.DataFrame({"high_pct": (h / pc - 1) * 100, "close_pct": (c / pc - 1) * 100}).dropna()
    g["give"] = g.high_pct - g.close_pct
    return g

gb = {}
hist = {}
for t in ["^N225", "^KS11", "^TWII"]:
    g = giveback(t)
    hist[t] = g
    gb[t] = {str(d.date()): dict(high=r2(g.loc[d, "high_pct"]), close=r2(g.loc[d, "close_pct"]), give=r2(g.loc[d, "give"]))
             for d in [PREV, ASOF]}
out["giveback"] = gb
# history: days when KOSPI and TWII both rose >=2% intraday and gave back >=1.5pt; how often consecutive; next-day
k, tw = hist["^KS11"], hist["^TWII"]
j = k.join(tw, lsuffix="_k", rsuffix="_t", how="inner")
j = j[j.index >= "2010-01-01"]
cond = (j.high_pct_k >= 2) & (j.give_k >= 1.5) & (j.high_pct_t >= 2) & (j.give_t >= 1.5)
days = j.index[cond]
consec = [d for i, d in enumerate(j.index[1:], 1) if cond.iloc[i] and cond.iloc[i - 1]]
kc = px["^KS11"].dropna()
nxt = []
for d in days:
    if d >= PREV:
        continue
    i = kc.index.get_loc(d)
    if i + 5 < len(kc):
        nxt.append(dict(date=str(d.date()), next1=r2((kc.iloc[i + 1] / kc.iloc[i] - 1) * 100),
                        next5=r2((kc.iloc[i + 5] / kc.iloc[i] - 1) * 100)))
n1 = [x["next1"] for x in nxt]
n5 = [x["next5"] for x in nxt]
out["giveback_hist"] = dict(period=f"{j.index[0].date()}〜{j.index[-1].date()}", n_days=int(cond.sum()),
                            dates_recent=[str(d.date()) for d in days[-8:]],
                            consecutive_pairs=[str(d.date()) for d in consec],
                            kospi_next1_median=r2(np.median(n1)) if n1 else None,
                            kospi_next1_up=int(sum(x > 0 for x in n1)), n_next=len(n1),
                            kospi_next5_median=r2(np.median(n5)) if n5 else None,
                            kospi_next5_up=int(sum(x > 0 for x in n5)))

# 60m path of 1321 / 1306 (vs previous close)
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    pc = float(jpc[t].dropna().loc[PREV])
    bd = b[b.index.tz_convert("Asia/Tokyo").normalize().tz_localize(None) == ASOF]
    bars[t] = dict(prev_close=pc, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.close / pc - 1) * 100),
                                         r2((r.high / pc - 1) * 100), int(r.volume)] for i, r in bd.iterrows()],
                   high=r2((bd.high.max() / pc - 1) * 100), close_eod=r2((jpc[t].loc[ASOF] / pc - 1) * 100))
out["bars"] = bars

# ---------- 2. Nikkei constituents: breadth, eq-weight, open->close reversal, contribution proxy
cons = [s for s in uni if s in jpc.columns]
c0, c1, o1, h1 = jpc.loc[PREV, cons], jpc.loc[ASOF, cons], jpo.loc[ASOF, cons], jph.loc[ASOF, cons]
d1 = (c1 / c0 - 1) * 100
fade = (h1 / c0 - 1) * 100 - d1
out["cons"] = dict(n=int(d1.notna().sum()), adv=int((d1 > 0).sum()), dec=int((d1 < 0).sum()),
                   eq_mean=r2(d1.mean()), median=r2(d1.median()),
                   adv_prev=int(((jpc.loc[PREV, cons] / jpc.iloc[-3][cons] - 1) > 0).sum()))
# price-weighted proxy (Nikkei is price weighted with par adjustment; we use raw price change share as proxy)
pw = (c1 - c0)
tot = pw.sum()
top = pw.sort_values()
out["cons"]["price_move_share_top5_up"] = [[uni[s]["name"], r2(d1[s])] for s in top.index[::-1][:5]]
out["cons"]["price_move_share_top5_dn"] = [[uni[s]["name"], r2(d1[s])] for s in top.index[:5]]
out["cons"]["biggest_fade"] = [[uni[s]["name"], r2((h1[s] / c0[s] - 1) * 100), r2(d1[s])] for s in fade.sort_values(ascending=False).index[:8]]
out["cons"]["top_up"] = [[uni[s]["name"], r2(d1[s])] for s in d1.sort_values(ascending=False).index[:6]]
out["cons"]["top_dn"] = [[uni[s]["name"], r2(d1[s])] for s in d1.sort_values().index[:6]]
# semis vs rest
semis = ["8035.T", "6857.T", "6920.T", "4062.T", "285A.T", "6146.T", "7735.T", "6526.T", "3436.T", "5803.T", "5801.T", "6981.T", "9984.T"]
semis = [s for s in semis if s in d1]
out["cons"]["ai_names"] = {uni[s]["name"]: dict(d1=r2(d1[s]), high=r2((h1[s] / c0[s] - 1) * 100)) for s in semis}
# NT ratio
topix = {"2026-12-01": 3905.01, "2026-12-02": 3917.10}  # reported (Nikkei)
nk = px["^N225"].dropna()
out["nt"] = dict(topix_d=r2((topix["2026-12-02"] / topix["2026-12-01"] - 1) * 100), nk_d=snap["^N225"]["d1"],
                 nt=round(float(nk.loc[ASOF]) / topix["2026-12-02"], 3), nt_prev=round(float(nk.loc[PREV]) / topix["2026-12-01"], 3))

# ---------- 3. Weak yen, autos fell: TOPIX-17 sector ETFs and yen sensitivity
sec = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品",
       "1622.T": "自動車・輸送機", "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス",
       "1627.T": "電力・ガス", "1628.T": "運輸・物流", "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
       "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
sr = {nm: r2((jpc.loc[ASOF, t] / jpc.loc[PREV, t] - 1) * 100) for t, nm in sec.items() if t in jpc}
out["sectors"] = dict(sorted(sr.items(), key=lambda x: -x[1]))
# yen: how often USDJPY +1% or more in a day (since 2000) and auto ETF reaction
yen = px["JPY=X"].dropna()
yr = (yen.pct_change() * 100).dropna()
auto = jpc["1622.T"].dropna()
ar = (auto.pct_change() * 100).dropna()
tp = jpc["1306.T"].dropna()
tr = (tp.pct_change() * 100).dropna()
both = pd.concat([yr.rename("yen"), ar.rename("auto"), tr.rename("topix")], axis=1).dropna()
both = both[both.index < ASOF]
big = both[both.yen >= 1.0]
out["yen"] = dict(usdjpy=r2(yen.loc[ASOF]), d1=r2(yr.loc[ASOF]),
                  sigma=snap["JPY=X"]["sigma"], high_since=str(yen[(yen >= yen.loc[ASOF]) & (yen.index < ASOF)].index.max().date())
                  if (yen[yen.index < ASOF] >= yen.loc[ASOF]).any() else None,
                  n_yen1pct_days_3y=int(len(big)), auto_up_share=r2((big.auto > 0).mean() * 100) if len(big) else None,
                  auto_minus_topix_median=r2((big.auto - big.topix).median()) if len(big) else None,
                  auto_today=sr.get("自動車・輸送機"), period=f"{both.index[0].date()}〜{both.index[-1].date()}",
                  corr_250=r2(both.yen.iloc[-250:].corr(both.auto.iloc[-250:] - both.topix.iloc[-250:])))
# banks vs yields: bank ETF
out["yen"]["banks_today"] = sr.get("銀行")
nissan = jpc["7201.T"].dropna()
out["nissan"] = dict(close=r2(nissan.loc[ASOF]), d1=r2((nissan.loc[ASOF] / nissan.loc[PREV] - 1) * 100),
                     d2=r2((nissan.loc[ASOF] / nissan.iloc[-3] - 1) * 100), low_3y=bool(nissan.loc[ASOF] <= nissan.min()),
                     first=str(nissan.index[0].date()))
autos = {"7203.T": "トヨタ", "7267.T": "ホンダ", "7201.T": "日産", "7270.T": "SUBARU", "7269.T": "スズキ", "7261.T": "マツダ", "7211.T": "三菱自"}
out["autos"] = {nm: r2(d1[t]) for t, nm in autos.items() if t in d1}

# ---------- 4. Asia split: Japan/Korea up vs Taiwan/HK/India/ASEAN down
asia = ["^N225", "^KS11", "^AXJO", "000001.SS", "^TWII", "^HSI", "^NSEI", "^JKSE", "^STI", "^KLSE"]
out["asia_split"] = {snap[t]["name"]: dict(d1=snap[t]["d1"], d21=snap[t]["d21"]) for t in asia if t in snap}
# India: 1-month vs Nifty pullbacks, oil
ni = px["^NSEI"].dropna()
out["india"] = dict(d2=r2((ni.loc[ASOF] / ni.loc[ni.index[ni.index < PREV][-1]] - 1) * 100),
                    from_high_21=r2((ni.loc[ASOF] / ni.iloc[-22:].max() - 1) * 100),
                    inr_d1=snap["INR=X"]["d1"], brent_d1=snap["BZ=F"]["d1"], wti_d1=snap["CL=F"]["d1"],
                    sensex_data_d1=snap["^BSESN"]["d1"])
# correlation of Nifty daily returns with WTI daily returns (prev day US close aligned), 250d
cl = (px["CL=F"].dropna().pct_change() * 100)
nr = (ni.pct_change() * 100)
al = pd.concat([nr.rename("n"), cl.rename("o")], axis=1).dropna().iloc[-250:]
out["india"]["corr_nifty_wti_250"] = r2(al.n.corr(al.o))

# ---------- 5. CME futures vs close
out["cme"] = dict(nkd=r2(px["NKD=F"].loc[ASOF]), vs_close=r2((px["NKD=F"].loc[ASOF] / nk.loc[ASOF] - 1) * 100),
                  nq_d1=snap["NQ=F"]["d1"], es_d1=snap["ES=F"]["d1"])

# ---------- 6. SBG / Advantest vs margin holders
m = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[r["name"], r["code"], r["close"], r["est_cost"], r["est_pnl_pct"], r["buy_chg_1d_pct"], r["buy_chg_5d_pct"]] for r in m["top"]]
out["margin_agg"] = m["top_agg"]

json.dump(out, open("insights/data/analysis/asia_2026-12-02.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("margin_top",)}, ensure_ascii=False, indent=0)[:9000])
print(out["margin_top"])

# ---------- 7. extras for big_moves: intraday reversal frequency among constituents, sparkline series
c_all, h_all = jpc[cons], jph[cons]
pc_all = c_all.shift(1)
hp = (h_all / pc_all - 1) * 100
cp = (c_all / pc_all - 1) * 100
rev = (hp >= 10) & (cp <= 0)
out["reversal_10pct"] = dict(period=f"{c_all.index[1].date()}〜{ASOF.date()}", n_cases=int(rev.sum().sum()),
                             today=[uni[s]["name"] for s in rev.columns[rev.loc[ASOF]]],
                             furukawa_cases=[str(d.date()) for d in rev.index[rev["5801.T"]]] if "5801.T" in rev else [])
nr7 = (jpc["7201.T"].pct_change() * 100).dropna()
out["nissan"]["sigma"] = r2(nr7.iloc[-1] / nr7.iloc[-251:-1].std())
out["nissan"]["n_as_big_3y"] = int((nr7.iloc[:-1] <= nr7.iloc[-1]).sum())


def spark(s, n=130):
    s = s.dropna().iloc[-n:]
    return [[str(d.date()), round(float(v), 2)] for d, v in s.items()]


out["series"] = {"^TWII": spark(px["^TWII"]), "^KS11": spark(px["^KS11"]), "JPY=X": spark(px["JPY=X"]),
                 "5801.T": spark(jpc["5801.T"]), "6857.T": spark(jpc["6857.T"])}
json.dump(out, open("insights/data/analysis/asia_2026-12-02.json", "w"), ensure_ascii=False, indent=1)
print(out["reversal_10pct"], out["nissan"])
