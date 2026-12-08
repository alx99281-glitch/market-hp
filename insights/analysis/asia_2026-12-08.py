"""Japan & Asia edition 2026-12-08: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-08 07:17 UTC, Yahoo Finance / JPX) and
daily-review/data/prices_jp.parquet (Nikkei 225 constituents + TOPIX-17 sector ETFs, includes 2026-12-08).
Reported values (TOPIX close, prime breadth, contribution of TEL+SBG, KOSPI flows) are cited in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-08")
PREV = pd.Timestamp("2026-12-07")
START = "2023-09-01"
out = {}
daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
intr = pd.read_parquet(D + "intraday_60m.parquet")
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jp["date"] = pd.to_datetime(jp["date"])
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
jpo = jp.pivot_table(index="date", columns="ticker", values="open")
jph = jp.pivot_table(index="date", columns="ticker", values="high")
jpl = jp.pivot_table(index="date", columns="ticker", values="low")
uni = {u["symbol"]: u for u in json.load(open("daily-review/data/universe_current_jp.detail.json"))}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


# ---------- 0. snapshot with sigma
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "000300.SS": "CSI300", "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET",
       "^AXJO": "ASX200", "^NSEI": "Nifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
       "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG",
       "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット", "2516.T": "グロース250ETF",
       "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1306.T": "TOPIX ETF", "1321.T": "日経225 ETF",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "CNY=X": "ドル人民元", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物",
       "BTC-USD": "ビットコイン", "GC=F": "金先物", "HG=F": "銅先物", "ZW=F": "小麦先物", "ZC=F": "トウモロコシ先物",
       "CL=F": "WTI", "SI=F": "銀先物", "NVDA": "エヌビディア", "^SOX": "SOX指数", "^VIX": "VIX", "TSM": "TSMC ADR"}
snap = {}
for t, nm in idx.items():
    src = px if t in px else None
    if t in ("1306.T", "1321.T"):
        s = jpc[t].dropna()
        H, L, O = jph[t], jpl[t], jpo[t]
    elif t in px:
        s = px[t].dropna()
        H, L, O = hi[t], lo[t], op[t]
    else:
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    if len(r) < 30:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    d = s.index[-1]
    prev = float(s.iloc[-2])
    hh, ll, oo = H.get(d, np.nan), L.get(d, np.nan), O.get(d, np.nan)
    snap[t] = dict(name=nm, date=str(d.date()), close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]),
                   sigma=r2(cur / sd), n_as_big_3y=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()),
                   open_pct=r2((oo / prev - 1) * 100),
                   high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   close_pos_in_range=r2((s.iloc[-1] - ll) / (hh - ll) * 100) if hh > ll else None,
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                   from_3y_high=r2((s.iloc[-1] / s[s.index >= START].max() - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Morning low -> closing high (reversal of the prior two days' morning-high/close-low)
def low_to_close(t, Hd, Ld, Cd):
    s = Cd[t].dropna()
    p = s.shift(1)
    lowp = (Ld[t].reindex(s.index) / p - 1) * 100
    cp = (s / p - 1) * 100
    hp = (Hd[t].reindex(s.index) / p - 1) * 100
    df = pd.DataFrame(dict(low=lowp, close=cp, high=hp)).dropna()
    return df[df.index >= START]

rev = {}
for t in ["^N225", "^KS11", "^TWII", "^HSI"]:
    df = low_to_close(t, hi, lo, px)
    today = df.loc[ASOF]
    swing = df.close - df.low
    cond = (df.low <= -1.0) & (df.close >= 0.5)
    rev[t] = dict(low=r2(today.low), close=r2(today.close), high=r2(today.high), swing_low_to_close=r2(swing.loc[ASOF]),
                  n_swing_ge_3y=int((swing.iloc[:-1] >= swing.loc[ASOF]).sum()), n_days=int(len(df) - 1),
                  n_low_le1_close_ge05_3y=int(cond.iloc[:-1].sum()))
out["reversal"] = rev
# Nikkei: after 2 days of morning-high/close-low, a morning-low/close-high day; similar past cases (low<=-1, close>=+0.5) and next-day/5-day
nk = low_to_close("^N225", hi, lo, px)
s = px["^N225"].dropna()
cond = (nk.low <= -1.0) & (nk.close >= 0.5)
cases = []
for d in nk.index[cond][:-1]:
    i = s.index.get_loc(d)
    cases.append(dict(date=str(d.date()), low=r2(nk.loc[d, "low"]), close=r2(nk.loc[d, "close"]),
                      next1=r2((s.iloc[i + 1] / s.iloc[i] - 1) * 100) if i + 1 < len(s) else None,
                      next5=r2((s.iloc[i + 5] / s.iloc[i] - 1) * 100) if i + 5 < len(s) else None))
n1 = [c["next1"] for c in cases if c["next1"] is not None]
n5 = [c["next5"] for c in cases if c["next5"] is not None]
out["n225_low_to_high_cases"] = dict(n=len(cases), cases=cases, next1_median=r2(np.median(n1)), next1_up_share=r2(np.mean(np.array(n1) > 0) * 100),
                                     next5_median=r2(np.median(n5)), next5_up_share=r2(np.mean(np.array(n5) > 0) * 100))
# 60m bars (JST) for 1321 and 1306
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    pc = float(jpc[t].dropna().loc[PREV])
    bd = b[b.index.tz_convert("Asia/Tokyo").normalize().tz_localize(None) == ASOF]
    bars[t] = dict(prev_close=pc, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pc - 1) * 100),
                                         r2((r.close / pc - 1) * 100), int(r.volume)] for i, r in bd.iterrows()],
                   close_eod=r2((jpc[t].loc[ASOF] / pc - 1) * 100))
out["bars"] = bars
# US 60m (SPY/QQQ/SMH) last bars — 23h trading not in Yahoo 60m; check NQ=F daily instead
out["nq_es"] = {t: snap[t] for t in ["NQ=F", "ES=F", "NKD=F"]}

# ---------- 2. Index-led vs breadth: Nikkei +0.65% vs TOPIX ~flat; constituents
cons = [s for s in uni if s in jpc.columns]
c0, c1, o1, l1, h1 = jpc.loc[PREV, cons], jpc.loc[ASOF, cons], jpo.loc[ASOF, cons], jpl.loc[ASOF, cons], jph.loc[ASOF, cons]
d1 = (c1 / c0 - 1) * 100
out["cons"] = dict(n=int(d1.notna().sum()), adv=int((d1 > 0).sum()), dec=int((d1 < 0).sum()), unch=int((d1 == 0).sum()),
                   eq_mean=r2(d1.mean()), median=r2(d1.median()),
                   top_up=[[uni[s]["name"], r2(d1[s]), r2((l1[s] / c0[s] - 1) * 100)] for s in d1.sort_values(ascending=False).index[:10]],
                   top_dn=[[uni[s]["name"], r2(d1[s])] for s in d1.sort_values().index[:10]])
# eq-weight vs Nikkei: how unusual is a gap of (Nikkei - eqweight) like today
hist = (jpc[cons].pct_change() * 100)
eq = hist.mean(axis=1)
n225r = (jpc["^N225"].pct_change() * 100) if "^N225" in jpc else (px["^N225"].pct_change() * 100)
gap = (n225r - eq).dropna()
gap = gap[gap.index >= START]
adv_share = (hist > 0).sum(axis=1) / hist.notna().sum(axis=1) * 100
out["index_vs_breadth"] = dict(n225=r2(n225r.loc[ASOF]), eq=r2(eq.loc[ASOF]), gap=r2(gap.loc[ASOF]),
                               n_gap_ge_3y=int((gap.iloc[:-1] >= gap.loc[ASOF]).sum()), n_days=int(len(gap) - 1),
                               adv_share=r2(adv_share.loc[ASOF]),
                               n_nk_up05_adv_lt50=int(((n225r >= 0.5) & (adv_share < 50)).loc[START:].iloc[:-1].sum()))
# Nikkei-TOPIX daily spread via ETFs 1321/1306 (close-to-close)
nt = (jpc["1321.T"].pct_change() - jpc["1306.T"].pct_change()) * 100
nt = nt[nt.index >= START].dropna()
out["nt_etf_spread"] = dict(today=r2(nt.loc[ASOF]), n_ge_3y=int((nt.iloc[:-1] >= nt.loc[ASOF]).sum()), n_days=int(len(nt) - 1),
                            sd=r2(nt.iloc[:-1].iloc[-250:].std()))
topix = {"2026-12-07": 3892.88, "2026-12-08": 3893.24}  # reported (FISCO / monex)
out["nt_ratio"] = dict(today=round(float(px["^N225"].loc[ASOF]) / topix["2026-12-08"], 3),
                       prev=round(float(px["^N225"].loc[PREV]) / topix["2026-12-07"], 3))
# AI names: low vs close
ai = ["8035.T", "9984.T", "6857.T", "285A.T", "4062.T", "6920.T", "6146.T", "7735.T", "6526.T", "5803.T", "5801.T", "6981.T", "6762.T", "3436.T"]
out["ai_names"] = {uni[s]["name"] if s in uni else s: dict(d1=r2(d1.get(s, np.nan)), low=r2((l1[s] / c0[s] - 1) * 100) if s in l1 else None,
                   open=r2((o1[s] / c0[s] - 1) * 100) if s in o1 else None) for s in ai if s in d1.index}
# simple price-weighted proxy share of TEL+SBG (no PAF): note only
# ---------- 3. Sectors (TOPIX-17 ETFs): what rose vs fell
sec = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品",
       "1622.T": "自動車・輸送機", "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス",
       "1627.T": "電力・ガス", "1628.T": "運輸・物流", "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
       "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
sr = {nm: r2((jpc.loc[ASOF, t] / jpc.loc[PREV, t] - 1) * 100) for t, nm in sec.items() if t in jpc and not np.isnan(jpc.loc[ASOF, t])}
out["sectors"] = dict(sorted(sr.items(), key=lambda x: -x[1]))
out["sectors_prev"] = {nm: r2((jpc.loc[PREV, t] / jpc.iloc[jpc.index.get_loc(PREV) - 1][t] - 1) * 100) for t, nm in sec.items() if t in jpc}
# Nikkei-sector breakdown on constituents
secs = pd.Series({s: uni[s].get("sector") for s in cons})
out["cons_sector_mean"] = d1.groupby(secs).mean().round(2).sort_values(ascending=False).to_dict()

# ---------- 4. Korea: KOSPI +2% / Hynix +2.9% while foreigners sold (reported). Korea vs Japan vs Taiwan intraday ranges
out["korea"] = {t: snap[t] for t in ["^KS11", "000660.KS", "005930.KS", "KRW=X"]}
# KOSPI low->close swing ranking already in reversal
# Korea-Japan correlation of same-day returns, 250d
rets = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^KLSE", "^STI"]})
rets = rets[rets.index >= START]
out["asia_corr_250d_vs_n225"] = rets.iloc[-251:-1].corr()["^N225"].round(2).to_dict()
out["asia_today"] = rets.loc[ASOF].round(2).to_dict()
out["asia_prev"] = rets.loc[PREV].round(2).to_dict()
# Taiwan after -5%: rebound typical? (from prior edition's list) next-day median of TWII after <= -4.5%
tw = px["^TWII"].dropna(); twr = tw.pct_change() * 100
big = twr[(twr.index >= START) & (twr <= -4.5)].index
nxt = [r2(twr.iloc[tw.index.get_loc(d) + 1]) for d in big if tw.index.get_loc(d) + 1 < len(tw)]
out["twii_after_big_drop"] = dict(dates=[str(d.date()) for d in big], next1=nxt, median=r2(np.median(nxt[:-1])) if len(nxt) > 1 else None,
                                  today=r2(twr.loc[ASOF]))

# ---------- 5. Kioxia: day after buyback spike; vs memory peers
k = {}
for t in ["285A.T", "000660.KS", "005930.KS", "MU", "SNDK", "WDC"]:
    s2 = px[t].dropna()
    k[t] = dict(date=str(s2.index[-1].date()), close=r2(s2.iloc[-1]), d1=r2(s2.pct_change().iloc[-1] * 100),
                d2=r2((s2.iloc[-1] / s2.iloc[-3] - 1) * 100))
k["285A.T"].update(open=snap["285A.T"]["open_pct"], low=snap["285A.T"]["low_pct"], high=snap["285A.T"]["high_pct"])
out["kioxia"] = k

# ---------- 6. Commodities: wheat / corn / copper jump; grain-related Japan names
com = {}
for t in ["ZW=F", "ZC=F", "ZS=F", "HG=F", "SI=F", "GC=F", "CL=F", "NG=F"]:
    s2 = px[t].dropna()
    r = (s2.pct_change() * 100).dropna(); r = r[r.index >= START]
    cur = r.iloc[-1]
    com[t] = dict(date=str(s2.index[-1].date()), d1=r2(cur), sigma=r2(cur / r.iloc[:-1].iloc[-250:].std()),
                  n_as_big_3y=int((r.iloc[:-1] >= cur).sum()) if cur > 0 else int((r.iloc[:-1] <= cur).sum()),
                  d21=r2((s2.iloc[-1] / s2.iloc[-22] - 1) * 100))
out["commodities"] = com

# ---------- 7. FX / rates
out["fx"] = {t: snap[t] for t in ["JPY=X", "KRW=X", "TWD=X", "INR=X", "IDR=X", "CNY=X"] if t in snap}
out["jgb_etf"] = snap.get("2510.T")

# ---------- 8. Malaysia / ASEAN weakness
for t in ["^KLSE", "^STI", "^JKSE", "^SET.BK"]:
    if t in snap:
        out.setdefault("asean", {})[t] = snap[t]
kl = px["^KLSE"].dropna(); klr = kl.pct_change() * 100
out["klci_2d"] = dict(d2=r2((kl.iloc[-1] / kl.iloc[-3] - 1) * 100),
                      n_2d_le_3y=int(((kl / kl.shift(2) - 1) * 100).loc[START:].iloc[:-1].le((kl.iloc[-1] / kl.iloc[-3] - 1) * 100).sum()),
                      from_3y_high=snap["^KLSE"]["from_3y_high"], d21=snap["^KLSE"]["d21"])

# ---------- 9. margin: latest stock-level changes
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("9984", "ソフトバンクG"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("8035", "東京エレクトロン"),
                 ("5803", "フジクラ"), ("8411", "みずほFG"), ("8306", "三菱UFJ"), ("7974", "任天堂"), ("6920", "レーザーテック")]:
    x = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (x.pct_change() * 100).dropna()
    if len(ch) < 10:
        continue
    cur = float(ch.iloc[-1])
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(cur), prev_chg=r2(ch.iloc[-2]), n_days=len(ch) - 1,
                    n_as_big_up=int((ch.iloc[:-1] >= cur).sum()) if cur > 0 else None,
                    n_as_big_drop=int((ch.iloc[:-1] <= cur).sum()) if cur < 0 else None, first=str(ch.index[0].date()))
out["margin_1d"] = mg
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()),
                                n_up=int((a["buy_shs"] > b["buy_shs"].reindex(a.index)).sum()),
                                n_down=int((a["buy_shs"] < b["buy_shs"].reindex(a.index)).sum()))


# ---------- 10. Did today undo yesterday? cross-sectional correlation of 225 constituents and sector ETFs, today vs yesterday
pp = jpc.index[jpc.index.get_loc(PREV) - 1]
d0 = (jpc.loc[PREV, cons] / jpc.loc[pp, cons] - 1) * 100
both = pd.concat([d0.rename("prev"), d1.rename("today")], axis=1).dropna()
sec_t = pd.Series(out["sectors"]); sec_p = pd.Series(out["sectors_prev"]).reindex(sec_t.index)
# history of the daily cross-sectional rank correlation (today vs previous day), 3y
hc = jpc[cons].pct_change()
hc = hc[hc.index >= START]
cc = [hc.iloc[i].rank().corr(hc.iloc[i - 1].rank()) for i in range(1, len(hc))]
cc = pd.Series(cc, index=hc.index[1:])
out["undo_yesterday"] = dict(rank_corr_225=r2(both.prev.rank().corr(both.today.rank())),
                             n_rank_corr_le_3y=int((cc.iloc[:-1] <= cc.iloc[-1]).sum()), n_days=int(len(cc) - 1),
                             sector_corr=r2(sec_t.corr(sec_p)),
                             defensive_today=r2(np.mean([out["sectors"][k] for k in ["食品", "医薬品", "電力・ガス", "小売"]])),
                             cyclical_today=r2(np.mean([out["sectors"][k] for k in ["鉄鋼・非鉄", "機械", "銀行", "電機・精密"]])),
                             defensive_prev=r2(np.mean([out["sectors_prev"][k] for k in ["食品", "医薬品", "電力・ガス", "小売"]])),
                             cyclical_prev=r2(np.mean([out["sectors_prev"][k] for k in ["鉄鋼・非鉄", "機械", "銀行", "電機・精密"]])))
# SBG / TEL low->close swings: how rare
sw = {}
for t in ["9984.T", "8035.T", "000660.KS", "^KS11"]:
    s2 = px[t].dropna(); p2 = s2.shift(1)
    x = ((s2 - lo[t].reindex(s2.index)) / p2 * 100).dropna()
    x = x[x.index >= START]
    sw[t] = dict(today=r2(x.iloc[-1]), n_ge_3y=int((x.iloc[:-1] >= x.iloc[-1]).sum()), n_days=int(len(x) - 1))
out["low_to_close_swing"] = sw

json.dump(out, open("insights/data/analysis/asia_2026-12-08.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "snapshot"}, ensure_ascii=False, default=str))
