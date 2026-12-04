"""Japan & Asia edition 2026-12-04: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-04 10:05 UTC, Yahoo Finance / JPX).
daily-review/data/prices_jp.parquet ends 2026-12-03, so constituent breadth for 12/4 uses reported values (cited in the edition).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-04")
out = {}
daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
intr = pd.read_parquet(D + "intraday_60m.parquet")


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


# ---------- 0. snapshot with sigma
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "000300.SS": "CSI300", "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET",
       "^AXJO": "ASX200", "^NSEI": "Nifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
       "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG",
       "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット", "2516.T": "グロース250ETF",
       "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "CNY=X": "ドル人民元", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物",
       "BTC-USD": "ビットコイン", "GC=F": "金先物", "CL=F": "WTI", "NVDA": "エヌビディア", "^SOX": "SOX指数",
       "^VIX": "VIX", "^VXEEM": "新興国VIX"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= "2023-09-01"]
    if len(r) < 30:
        continue
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    d = s.index[-1]
    prev = float(s.iloc[-2])
    hh, ll = hi[t].get(d, np.nan), lo[t].get(d, np.nan)
    snap[t] = dict(name=nm, date=str(d.date()), close=r2(s.iloc[-1]), d1=r2(cur), prev_d1=r2(r.iloc[-2]),
                   sigma=r2(cur / sd), n_as_big_3y=int((h <= cur).sum() if cur < 0 else (h >= cur).sum()),
                   high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   close_pos_in_range=r2((s.iloc[-1] - ll) / (hh - ll) * 100) if hh > ll else None,
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap

# ---------- 1. reversal: high above prev close, close far below. Count past such days (3y window)
rev = {}
for t in ["^N225", "^KS11", "^TWII", "9984.T", "285A.T", "6857.T", "000660.KS"]:
    s = px[t].dropna()
    p = s.shift(1)
    H = hi[t].reindex(s.index)
    up = (H / p - 1) * 100
    dn = (s / p - 1) * 100
    swing = up - dn
    df = pd.DataFrame({"up": up, "dn": dn, "swing": swing}).dropna()
    df = df[df.index >= "2023-09-01"]
    cur = df.iloc[-1]
    hist = df.iloc[:-1]
    cond = (hist.up >= min(cur.up, 1.0) * 0.999) & (hist.dn <= cur.dn)
    rev[t] = dict(high_vs_prev=r2(cur.up), close_vs_prev=r2(cur.dn), high_to_close=r2(cur.swing),
                  n_days_3y=len(hist), n_swing_ge=int((hist.swing >= cur.swing).sum()),
                  similar_days=[str(x.date()) for x in hist[cond].index],
                  swing_rank_pct=r2((hist.swing < cur.swing).mean() * 100))
out["reversal"] = rev

# Nikkei: intraday range in yen and % vs history
s = px["^N225"]
rng = (hi["^N225"] - lo["^N225"]).dropna()
rngp = ((hi["^N225"] - lo["^N225"]) / s.shift(1) * 100).dropna()
rngp = rngp[rngp.index >= "2023-09-01"]
out["n225_range"] = dict(range_yen=r2(rng.iloc[-1]), range_pct=r2(rngp.iloc[-1]),
                         n_larger_pct_3y=int((rngp.iloc[:-1] >= rngp.iloc[-1]).sum()),
                         larger_days=[str(x.date()) for x in rngp.iloc[:-1][rngp.iloc[:-1] >= rngp.iloc[-1]].index])

# ---------- 2. intraday 60m path 1306/1321 (UTC -> JST)
ip = {}
for t in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == t].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.tz_convert("Asia/Tokyo")
    x["d"] = x["date"].dt.date
    days = sorted(x["d"].unique())
    prevc = float(x[x.d == days[-2]].close.iloc[-1])
    today = x[x.d == days[-1]]
    ip[t] = dict(prev_close_60m=r2(prevc), bars=[dict(jst=str(r.date.strftime("%H:%M")), high=r2((r.high / prevc - 1) * 100),
                 low=r2((r.low / prevc - 1) * 100), close=r2((r.close / prevc - 1) * 100)) for r in today.itertuples()])
out["intraday"] = ip
out["nt_proxy"] = "1321/1306 ratio change: " + str(r2(((ip["1321.T"]["bars"][-1]["close"] + 100) / (ip["1306.T"]["bars"][-1]["close"] + 100) - 1) * 100))

# ---------- 3. KOSPI -5%: after 6-day run, history of >=4% drops and next days
k = px["^KS11"].dropna()
kr = k.pct_change() * 100
kr3 = kr[kr.index >= "2023-09-01"]
big = kr3.iloc[:-1][kr3.iloc[:-1] <= -4]
nxt = []
for d in big.index:
    i = k.index.get_loc(d)
    if i + 5 < len(k):
        nxt.append(dict(date=str(d.date()), d1=r2(kr.iloc[i]), next1=r2(kr.iloc[i + 1]),
                        next5=r2((k.iloc[i + 5] / k.iloc[i] - 1) * 100),
                        prior6=r2((k.iloc[i - 1] / k.iloc[i - 7] - 1) * 100)))
out["kospi_big_drops"] = dict(today=r2(kr.iloc[-1]), prior6_days=r2((k.iloc[-2] / k.iloc[-8] - 1) * 100), n=len(nxt),
                              cases=nxt,
                              median_next1=r2(np.median([c["next1"] for c in nxt])) if nxt else None,
                              median_next5=r2(np.median([c["next5"] for c in nxt])) if nxt else None)

# ---------- 4. Japan vs Korea vs Taiwan sensitivity: today's ratio vs typical beta (last 250d)
rets = px[["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^AXJO"]].pct_change() * 100
rets = rets[rets.index >= "2023-09-01"]
last = rets.loc[ASOF]
win = rets.iloc[-251:-1]
beta = {c: r2(np.cov(win[c].dropna().align(win["^KS11"].dropna(), join="inner")[0],
                    win[c].dropna().align(win["^KS11"].dropna(), join="inner")[1])[0, 1] / win["^KS11"].var())
        for c in rets.columns if c != "^KS11"}
out["asia_vs_kospi"] = dict(today=last.round(2).to_dict(), beta_to_kospi_250d=beta,
                            implied_by_beta={c: r2(beta[c] * last["^KS11"]) for c in beta})
# India: days when KOSPI <= -3%: how often Nifty up
kk = rets["^KS11"]
m = rets[kk <= -3].iloc[:-1]
out["india_on_kospi_selloffs"] = dict(n=len(m), nifty_up=int((m["^NSEI"] > 0).sum()), median_nifty=r2(m["^NSEI"].median()),
                                      dates=[str(x.date()) for x in m.index])

# ---------- 5. Yen on Nikkei big down days
nk = rets["^N225"]
fx = (px["JPY=X"].pct_change() * 100).reindex(rets.index)
bd = nk[nk <= -2.5].iloc[:-1]
yy = fx.reindex(bd.index)
out["yen_on_big_down"] = dict(n=len(bd), yen_weaker=int((yy > 0).sum()), yen_stronger=int((yy < 0).sum()),
                              median_usdjpy=r2(yy.median()), today_usdjpy=r2(fx.iloc[-1]),
                              usdjpy_close=r2(px["JPY=X"].iloc[-1]))

# ---------- 6. AI basket vs others, and the SoftBank +15% -> -7% swing
ai = ["6857.T", "8035.T", "9984.T", "285A.T", "4062.T", "000660.KS", "005930.KS", "2330.TW"]
tab = []
for t in ai:
    d = snap[t]
    tab.append(dict(t=t, name=d["name"], d1=d["d1"], high=d["high_pct"], low=d["low_pct"], pos=d["close_pos_in_range"],
                    sigma=d["sigma"], n_as_big=d["n_as_big_3y"], d5=d["d5"]))
out["ai_table"] = tab
# SoftBank: days with high>=+10% (3y)
sb = px["9984.T"]
sbh = (hi["9984.T"] / sb.shift(1) - 1) * 100
sbc = sb.pct_change() * 100
q = pd.DataFrame({"h": sbh, "c": sbc}).dropna()
q = q[q.index >= "2023-09-01"]
out["softbank_high10"] = [dict(date=str(i.date()), high=r2(r.h), close=r2(r.c)) for i, r in q[q.h >= 10].iterrows()]

# ---------- 7. CME Nikkei futures vs cash close
out["nkd_vs_cash"] = dict(nkd=r2(px["NKD=F"].iloc[-1]), n225=r2(px["^N225"].iloc[-1]),
                          gap_pct=r2((px["NKD=F"].iloc[-1] / px["^N225"].iloc[-1] - 1) * 100))
# US prior night
us = {}
for t in ["^SOX", "NVDA", "^GSPC", "^NDX", "MU", "SNDK", "ORCL", "MSFT", "AVGO", "CRWV"]:
    s = px[t].dropna()
    us[t] = dict(date=str(s.index[-1].date()), d1=r2(s.pct_change().iloc[-1] * 100))
out["us_prev"] = us

json.dump(out, open("insights/data/analysis/asia_2026-12-04.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=0, default=str)[:12000])

# ---------- 8. margin: 1-day change in buy shares on 12/3 (rally day) vs history
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("9984", "ソフトバンクG"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("8035", "東京エレクトロン"), ("5803", "フジクラ")]:
    x = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (x.pct_change() * 100).dropna()
    if len(ch) < 10:
        continue
    cur = float(ch.iloc[-1])
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(cur), n_days=len(ch) - 1,
                    n_as_big_drop=int((ch.iloc[:-1] <= cur).sum()) if cur < 0 else None,
                    first=str(ch.index[0].date()))
out["margin_1d"] = mg
json.dump(out, open("insights/data/analysis/asia_2026-12-04.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(mg, ensure_ascii=False))
