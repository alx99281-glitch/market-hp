"""Japan & Asia edition 2026-12-03: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-03 10:06 UTC, Yahoo Finance / JPX), daily-review/data/prices_jp.parquet
(Nikkei 225 constituents and TOPIX-17 sector ETFs, includes 2026-12-03). Reported values (TOPIX, breadth, contributions,
KOSPI flows, HSI tech, Uniqlo sales) are cited with sources in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-03")
PREV = pd.Timestamp("2026-12-02")
PREV2 = pd.Timestamp("2026-12-01")
out = {}
daily = pd.read_parquet(D + "daily.parquet")
px = daily.pivot_table(index="date", columns="ticker", values="close")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
intr = pd.read_parquet(D + "intraday_60m.parquet")
jp = pd.read_parquet("daily-review/data/prices_jp.parquet")
jpc = jp.pivot_table(index="date", columns="ticker", values="close")
jph = jp.pivot_table(index="date", columns="ticker", values="high")
jpl = jp.pivot_table(index="date", columns="ticker", values="low")
uni = {u["symbol"]: u for u in json.load(open("daily-review/data/universe_current_jp.detail.json"))}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


# ---------- 0. snapshot
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "000300.SS": "CSI300", "^STI": "シンガポールSTI", "^JKSE": "インドネシア総合", "^KLSE": "マレーシアKLCI",
       "^SET.BK": "タイSET", "^AXJO": "豪ASX200", "^NSEI": "インドNifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC",
       "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン",
       "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン", "2516.T": "グロース250ETF",
       "1343.T": "東証REIT ETF", "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー",
       "IDR=X": "ドルルピア", "CNY=X": "ドル人民元", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物",
       "ES=F": "S&P500先物", "BTC-USD": "ビットコイン", "GC=F": "金先物", "CL=F": "WTI", "NVDA": "エヌビディア",
       "^SOX": "SOX指数", "GOOGL": "アルファベット"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= "2000-01-01"]
    if len(r) < 30:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    prev = float(s.iloc[-2])
    d = s.index[-1]
    snap[t] = dict(name=nm, date=str(d.date()), close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]),
                   sigma=r2(cur / sd), n_as_big=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()),
                   since=str(h.index[0].date()), high_pct=r2((hi[t].get(d, np.nan) / prev - 1) * 100),
                   low_pct=r2((lo[t].get(d, np.nan) / prev - 1) * 100),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["indices"] = snap

# ---------- 1. Pattern break: high->close for three days, 60m path
gb = {}
for t in ["^N225", "^KS11", "^TWII", "000660.KS", "005930.KS", "2330.TW"]:
    c = px[t].dropna()
    rows = {}
    for d in [PREV2, PREV, ASOF]:
        if d not in c.index:
            continue
        pc = c.iloc[c.index.get_loc(d) - 1]
        rows[str(d.date())] = dict(high=r2((hi[t][d] / pc - 1) * 100), close=r2((c[d] / pc - 1) * 100),
                                   close_in_range=r2((c[d] - lo[t][d]) / (hi[t][d] - lo[t][d]) * 100))
    gb[t] = rows
out["high_close"] = gb
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    pc = float(jpc[t].dropna().loc[PREV])
    bd = b[b.index.tz_convert("Asia/Tokyo").normalize().tz_localize(None) == ASOF]
    bars[t] = dict(prev_close=pc, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.close / pc - 1) * 100),
                                         r2((r.high / pc - 1) * 100), r2((r.low / pc - 1) * 100)] for i, r in bd.iterrows()],
                   close_eod=r2((jpc[t].loc[ASOF] / pc - 1) * 100))
out["bars"] = bars

# ---------- 2. NVDA fell overnight but Asian chip names rose: how often?
nv = (px["NVDA"].dropna().pct_change() * 100)
sox = (px["^SOX"].dropna().pct_change() * 100)
us_prev = pd.Timestamp("2026-12-02")
out["us_overnight"] = dict(nvda=r2(nv.get(us_prev)), sox=r2(sox.get(us_prev)), googl=r2((px["GOOGL"].pct_change() * 100).get(us_prev)))
asia_chip = {"6857.T": jpc["6857.T"] if "6857.T" in jpc else px["6857.T"], "000660.KS": px["000660.KS"], "2330.TW": px["2330.TW"]}
ar = pd.concat({k: (v.dropna().pct_change() * 100) for k, v in asia_chip.items()}, axis=1)
# align: Asia day d vs US previous session (last US date < d)
nvs = nv.dropna()
rec = []
for d in ar.dropna().index:
    prior = nvs.index[nvs.index < d]
    if len(prior) == 0:
        continue
    rec.append((d, nvs.loc[prior[-1]], *ar.loc[d].values))
al = pd.DataFrame(rec, columns=["d", "nvda", "adv", "skh", "tsmc"]).set_index("d")
al = al[al.index < ASOF]
sel = al[al.nvda <= -3]
out["nvda_down_asia_up"] = dict(period=f"{al.index[0].date()}〜{al.index[-1].date()}", n_nvda_down3=int(len(sel)),
                                n_all_three_up=int(((sel.adv > 0) & (sel.skh > 0) & (sel.tsmc > 0)).sum()),
                                n_all_three_up_2pct=int(((sel.adv > 2) & (sel.skh > 2) & (sel.tsmc > 0)).sum()),
                                median_adv=r2(sel.adv.median()), median_skh=r2(sel.skh.median()), median_tsmc=r2(sel.tsmc.median()),
                                today=dict(adv=r2(ar.loc[ASOF, "6857.T"]), skh=r2(ar.loc[ASOF, "000660.KS"]), tsmc=r2(ar.loc[ASOF, "2330.TW"])))

# ---------- 3. Nikkei constituents breadth, NT
cons = [s for s in uni if s in jpc.columns]
c0, c1, h1 = jpc.loc[PREV, cons], jpc.loc[ASOF, cons], jph.loc[ASOF, cons]
d1 = (c1 / c0 - 1) * 100
dprev = (jpc.loc[PREV, cons] / jpc.loc[PREV2, cons] - 1) * 100
out["cons"] = dict(n=int(d1.notna().sum()), adv=int((d1 > 0).sum()), dec=int((d1 < 0).sum()), eq_mean=r2(d1.mean()),
                   median=r2(d1.median()), adv_prev=int((dprev > 0).sum()),
                   top_up=[[uni[s]["name"], r2(d1[s])] for s in d1.sort_values(ascending=False).index[:10]],
                   top_dn=[[uni[s]["name"], r2(d1[s])] for s in d1.sort_values().index[:8]],
                   close_near_high_share=r2(((h1 - c1) / c0 * 100 <= 0.5).mean() * 100))
semis = ["8035.T", "6857.T", "6920.T", "4062.T", "285A.T", "6146.T", "7735.T", "6526.T", "3436.T", "5803.T", "5801.T", "6981.T", "9984.T", "6762.T"]
out["cons"]["ai_names"] = {uni[s]["name"]: dict(d1=r2(d1[s]), high=r2((h1[s] / c0[s] - 1) * 100)) for s in semis if s in d1}
ai = [s for s in semis if s in d1]
rest = [s for s in cons if s not in ai]
out["cons"]["ex_ai_adv_share"] = r2((d1[rest] > 0).mean() * 100)
out["cons"]["ex_ai_eq_mean"] = r2(d1[rest].mean())
topix = {"2026-12-02": 3917.10, "2026-12-03": 3985.45}  # reported (Nikkei)
nk = px["^N225"].dropna()
out["nt"] = dict(topix_d=r2((topix["2026-12-03"] / topix["2026-12-02"] - 1) * 100), nk_d=snap["^N225"]["d1"],
                 nt=round(float(nk.loc[ASOF]) / topix["2026-12-03"], 3), nt_prev=round(float(nk.loc[PREV]) / topix["2026-12-02"], 3))
# how often: N225 >= +1.5% and TOPIX ETF (1306) beat N225 ETF (1321)  (3y)
e = pd.concat([(jpc["1321.T"].pct_change() * 100).rename("nk"), (jpc["1306.T"].pct_change() * 100).rename("tp")], axis=1).dropna()
eh = e[e.index < ASOF]
big = eh[eh.nk >= 1.5]
out["nt"]["etf_today"] = dict(nk=r2(e.loc[ASOF, "nk"]), tp=r2(e.loc[ASOF, "tp"]))
out["nt"]["hist"] = dict(period=f"{eh.index[0].date()}〜{eh.index[-1].date()}", n_nk_up15=int(len(big)),
                         n_topix_beat=int((big.tp > big.nk).sum()))
# breadth history on constituents: adv share on days N225 >= +1.5%
allc = jpc[cons]
adv_share = ((allc.pct_change() > 0).sum(axis=1) / allc.pct_change().notna().sum(axis=1) * 100)
nkr = (nk.pct_change() * 100)
bb = pd.concat([adv_share.rename("adv"), nkr.rename("nk")], axis=1).dropna()
bb = bb[(bb.index > allc.index[0]) & (bb.index < ASOF)]
bb_up = bb[bb.nk >= 1.5]
out["cons"]["adv_share_today"] = r2(adv_share.loc[ASOF])
out["cons"]["adv_share_on_up15_days_median"] = r2(bb_up.adv.median())
out["cons"]["n_up15_days"] = int(len(bb_up))

# ---------- 4. Sectors
sec = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品",
       "1622.T": "自動車・輸送機", "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス",
       "1627.T": "電力・ガス", "1628.T": "運輸・物流", "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
       "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
sr = {nm: r2((jpc.loc[ASOF, t] / jpc.loc[PREV, t] - 1) * 100) for t, nm in sec.items() if t in jpc}
out["sectors"] = dict(sorted(sr.items(), key=lambda x: -x[1]))
out["sectors_up"] = int(sum(v > 0 for v in sr.values()))
# pharma ETF at 3y high?
ph = jpc["1621.T"].dropna()
out["pharma"] = dict(close=r2(ph.loc[ASOF]), is_3y_high=bool(ph.loc[ASOF] >= ph.max()), d21=r2((ph.iloc[-1] / ph.iloc[-22] - 1) * 100),
                     first=str(ph.index[0].date()),
                     names={uni[s]["name"]: r2(d1[s]) for s in ["4502.T", "4503.T", "4568.T", "4519.T", "4523.T", "4578.T", "4507.T", "4151.T"] if s in d1})

# ---------- 5. Fast Retailing
fr = jpc["9983.T"].dropna()
frr = (fr.pct_change() * 100).dropna()
cur = frr.loc[ASOF]
h = frr[frr.index < ASOF]
out["fastretailing"] = dict(close=r2(fr.loc[ASOF]), d1=r2(cur), sigma=r2(cur / h.iloc[-250:].std()),
                            n_as_big_3y=int((h <= cur).sum()), period=f"{h.index[0].date()}〜{ASOF.date()}",
                            last_as_big=str(h[h <= cur].index.max().date()) if (h <= cur).any() else None,
                            d21_before=r2((fr.loc[PREV] / fr.iloc[-23] - 1) * 100),
                            high_pct=r2((jph.loc[ASOF, "9983.T"] / fr.loc[PREV] - 1) * 100),
                            retail_etf=sr.get("小売"))
# other retailers in 225
ret = ["3382.T", "8267.T", "3099.T", "7453.T", "9843.T", "3092.T", "8233.T", "2914.T"]
out["fastretailing"]["peers"] = {uni[s]["name"]: r2(d1[s]) for s in ret if s in d1}
# FR worst-day history around monthly sales: same-sized falls list
out["fastretailing"]["big_falls"] = [[str(d.date()), r2(v)] for d, v in h[h <= -5].items()]

# ---------- 6. Korea +3% while HK down; KRW/JPY
k = (px["^KS11"].dropna().pct_change() * 100)
hs = (px["^HSI"].dropna().pct_change() * 100)
kj = pd.concat([k.rename("k"), hs.rename("h")], axis=1).dropna()
kj = kj[(kj.index >= "2010-01-01") & (kj.index < ASOF)]
sel = kj[(kj.k >= 3) & (kj.h < 0)]
out["korea_hk"] = dict(period=f"{kj.index[0].date()}〜{kj.index[-1].date()}", n_k3=int((kj.k >= 3).sum()), n_k3_hk_down=int(len(sel)),
                       dates=[str(d.date()) for d in sel.index[-6:]])
# KOSPI streak
kc = px["^KS11"].dropna()
streak = 0
for v in reversed(kc.pct_change().dropna().values):
    if v > 0:
        streak += 1
    else:
        break
out["korea_hk"]["kospi_streak"] = streak
out["korea_hk"]["kospi_streak_gain"] = r2((kc.iloc[-1] / kc.iloc[-1 - streak] - 1) * 100)
krwjpy = (px["KRW=X"] / px["JPY=X"]).dropna()  # won per yen
out["krwjpy"] = dict(won_per_100yen=r2(krwjpy.iloc[-1] * 100), date=str(krwjpy.index[-1].date()),
                     prev=r2(krwjpy.iloc[-2] * 100),
                     low_since=str(krwjpy[(krwjpy <= krwjpy.iloc[-1]) & (krwjpy.index < krwjpy.index[-1])].index.max().date())
                     if (krwjpy.iloc[:-1] <= krwjpy.iloc[-1]).any() else None,
                     first=str(krwjpy.index[0].date()))
# lowest won per yen = yen weakest vs won; find "yen weak since"
out["krwjpy"]["yen_weakest_since"] = out["krwjpy"]["low_since"]

# ---------- 7. Nikkei 6-day streak history
s = nk
streak = 0
for v in reversed(s.pct_change().dropna().values):
    if v > 0:
        streak += 1
    else:
        break
gain = (s.iloc[-1] / s.iloc[-1 - streak] - 1) * 100
r6 = (s / s.shift(6) - 1) * 100
up6 = (s.pct_change() > 0).astype(int).rolling(6).sum() == 6
ev = r6[(up6) & (r6 >= 7.5) & (r6.index >= "2000-01-01") & (r6.index < ASOF)]
# de-cluster: keep first of consecutive days
evd = []
for d in ev.index:
    if not evd or (d - evd[-1]).days > 10:
        evd.append(d)
fw = []
for d in evd:
    i = s.index.get_loc(d)
    if i + 5 < len(s):
        fw.append(dict(date=str(d.date()), r6=r2(r6[d]), next1=r2((s.iloc[i + 1] / s.iloc[i] - 1) * 100),
                       next5=r2((s.iloc[i + 5] / s.iloc[i] - 1) * 100),
                       next20=r2((s.iloc[i + 20] / s.iloc[i] - 1) * 100) if i + 20 < len(s) else None))
n5 = [x["next5"] for x in fw]
n20 = [x["next20"] for x in fw if x["next20"] is not None]
out["streak"] = dict(days=streak, gain=r2(gain), n_events=len(fw), events=fw,
                     next5_median=r2(np.median(n5)) if n5 else None, next5_up=int(sum(x > 0 for x in n5)),
                     next20_median=r2(np.median(n20)) if n20 else None, next20_up=int(sum(x > 0 for x in n20)), n20=len(n20),
                     from_low=r2((s.iloc[-1] / s.iloc[-1 - streak] - 1) * 100))

# ---------- 8. Yen, CME futures vs cash
yen = px["JPY=X"].dropna()
out["yen"] = dict(usdjpy=r2(yen.iloc[-1]), d1=snap["JPY=X"]["d1"], prev=r2(yen.iloc[-2]),
                  autos=sr.get("自動車・輸送機"), banks=sr.get("銀行"))
autos = {"7203.T": "トヨタ", "7267.T": "ホンダ", "7201.T": "日産", "7270.T": "SUBARU", "7269.T": "スズキ", "7261.T": "マツダ"}
out["yen"]["auto_names"] = {nm: r2(d1[t]) for t, nm in autos.items() if t in d1}
out["cme"] = dict(nkd=r2(px["NKD=F"].iloc[-1]), vs_close=r2((px["NKD=F"].iloc[-1] / nk.loc[ASOF] - 1) * 100),
                  nkd_prev=r2(px["NKD=F"].iloc[-2]), nq_d1=snap["NQ=F"]["d1"], es_d1=snap["ES=F"]["d1"])
# typical NKD vs cash gap at this fetch time: previous days' (NKD close vs N225 same date)
gap = ((px["NKD=F"] / px["^N225"] - 1) * 100).dropna()
out["cme"]["gap_hist_median_60"] = r2(gap.iloc[-61:-1].median())
out["cme"]["gap_hist_p10_60"] = r2(gap.iloc[-61:-1].quantile(0.1))

# ---------- 9. margin
m = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[r["name"], r["code"], r["close"], r["est_cost"], r["est_pnl_pct"], r["buy_chg_1d_pct"], r["buy_chg_5d_pct"]] for r in m["top"]]
out["margin_agg"] = m["top_agg"]
out["margin_stock_date"] = m["stock_date"]


def spark(s, n=130):
    s = s.dropna().iloc[-n:]
    return [[str(d.date()), round(float(v), 2)] for d, v in s.items()]


out["series"] = {"^KS11": spark(px["^KS11"]), "9983.T": spark(jpc["9983.T"]), "1621.T": spark(jpc["1621.T"]),
                 "^N225": spark(px["^N225"]), "KRWJPY": spark(krwjpy * 100), "9984.T": spark(jpc["9984.T"]),
                 "3436.T": spark(jpc["3436.T"]) if "3436.T" in jpc else []}
json.dump(out, open("insights/data/analysis/asia_2026-12-03.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("series",)}, ensure_ascii=False, indent=0))

# ---------- 10. extras for big_moves
ext = {}
for t, src in [("2516.T", px), ("BTC-USD", px), ("NKD=F", px)]:
    out["series"][t] = spark(src[t])
for t in ["5706.T", "3436.T", "4004.T"]:
    if t in jpc:
        s_ = jpc[t].dropna()
        r_ = (s_.pct_change() * 100).dropna()
        h_ = r_[r_.index < ASOF]
        ext[t] = dict(name=uni.get(t, {}).get("name", t), d1=r2(r_.loc[ASOF]), sigma=r2(r_.loc[ASOF] / h_.iloc[-250:].std()),
                      n_as_big_3y=int((h_ >= r_.loc[ASOF]).sum()), d21=r2((s_.iloc[-1] / s_.iloc[-22] - 1) * 100))
        out["series"][t] = spark(s_)
g = (px["2516.T"].dropna().pct_change() * 100).dropna()
ext["2516.T"] = dict(d1=r2(g.iloc[-1]), n_as_big=int((g.iloc[:-1] >= g.iloc[-1]).sum()), since=str(g.index[0].date()),
                     last_as_big=str(g.iloc[:-1][g.iloc[:-1] >= g.iloc[-1]].index.max().date()))
b = (px["BTC-USD"].dropna().pct_change() * 100).dropna()
ext["BTC"] = dict(last_as_big=str(b.iloc[:-1][b.iloc[:-1] <= b.iloc[-1]].index.max().date()))
cand = json.load(open("insights/data/analysis/asia_2026-12-03_big_moves_candidates.json"))
for x in cand["relative"]:
    if x["key"] == "^NSEI":
        out["series"]["NSEI_rel"] = x["series"]
out["extras"] = ext
json.dump(out, open("insights/data/analysis/asia_2026-12-03.json", "w"), ensure_ascii=False, indent=1)
print(ext)
