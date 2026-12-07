"""Japan & Asia edition 2026-12-07: verification analyses.
Data: /tmp/market-data (GitHub Actions 2026-12-07 10:05 UTC, Yahoo Finance / JPX).
daily-review/data/prices_jp.parquet ends 2026-12-04, so 12/7 constituent breadth/contribution/sectors use reported values.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-07")
START = "2023-09-01"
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
       "BTC-USD": "ビットコイン", "GC=F": "金先物", "CL=F": "WTI", "BZ=F": "ブレント", "NVDA": "エヌビディア",
       "^SOX": "SOX指数", "^VIX": "VIX", "^VXEEM": "新興国VIX", "TSM": "TSMC ADR"}
snap = {}
for t, nm in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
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
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                   from_3y_high=r2((s.iloc[-1] / s[s.index >= START].max() - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Taiwan -5% while KOSPI -0.3% and Nikkei -0.5%: how rare is the gap
rets = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^AXJO", "^JKSE"]})
rets = rets[rets.index >= START]
last = rets.loc[ASOF]
win = rets.iloc[-251:-1]
beta = {}
for c in ["^N225", "^KS11", "^HSI", "^NSEI", "^STI"]:
    a, b = win[c].align(win["^TWII"], join="inner")
    ok = a.notna() & b.notna()
    beta[c] = r2(np.cov(a[ok], b[ok])[0, 1] / b[ok].var())
gap = (rets["^TWII"] - rets["^KS11"]).dropna()
gapn = (rets["^TWII"] - rets["^N225"]).dropna()
out["taiwan_gap"] = dict(today=last.round(2).to_dict(), beta_to_twii_250d=beta,
                         implied_by_beta={c: r2(beta[c] * last["^TWII"]) for c in beta},
                         twii_minus_kospi=r2(gap.iloc[-1]), n_gap_le_3y=int((gap.iloc[:-1] <= gap.iloc[-1]).sum()),
                         twii_minus_n225=r2(gapn.iloc[-1]), n_gapn_le_3y=int((gapn.iloc[:-1] <= gapn.iloc[-1]).sum()),
                         corr_250d=win.corr().loc["^TWII"].round(2).to_dict())
# TWII >=5% drops in window and after
tw = px["^TWII"].dropna()
twr = tw.pct_change() * 100
cases = []
for d in twr[(twr.index >= START) & (twr <= -4.5)].index[:-1]:
    i = tw.index.get_loc(d)
    cases.append(dict(date=str(d.date()), d1=r2(twr.iloc[i]),
                      next1=r2(twr.iloc[i + 1]) if i + 1 < len(tw) else None,
                      next5=r2((tw.iloc[i + 5] / tw.iloc[i] - 1) * 100) if i + 5 < len(tw) else None,
                      n225_same=r2(rets["^N225"].get(d, np.nan)), kospi_same=r2(rets["^KS11"].get(d, np.nan))))
out["twii_big_drops"] = dict(n=len(cases), cases=cases, from_3y_high=snap["^TWII"]["from_3y_high"],
                             d5=snap["^TWII"]["d5"], d21=snap["^TWII"]["d21"])

# ---------- 2. Morning high -> close lower: Nikkei, KOSPI, TWII; 60m path
rev = {}
for t in ["^N225", "^KS11", "^TWII", "285A.T", "6857.T", "8035.T", "9984.T"]:
    s = px[t].dropna()
    p = s.shift(1)
    rev[t] = dict(open=r2((op[t].get(ASOF) / p.iloc[-1] - 1) * 100), high=r2((hi[t].get(ASOF) / p.iloc[-1] - 1) * 100),
                  low=r2((lo[t].get(ASOF) / p.iloc[-1] - 1) * 100), close=r2((s.iloc[-1] / p.iloc[-1] - 1) * 100))
out["intraday_range"] = rev
# second day in a row: high >= +1% and close <= -0.5% for Nikkei
s = px["^N225"].dropna()
hp = (hi["^N225"].reindex(s.index) / s.shift(1) - 1) * 100
cp = s.pct_change() * 100
fade = ((hp >= 0.8) & (cp <= -0.5))
fade = fade[fade.index >= START]
two = fade & fade.shift(1, fill_value=False)
out["n225_fade"] = dict(today=bool(fade.iloc[-1]), prev=bool(fade.iloc[-2]), n_fade_days_3y=int(fade.iloc[:-1].sum()),
                        n_two_in_row_3y=int(two.iloc[:-1].sum()), two_in_row_dates=[str(x.date()) for x in two.iloc[:-1][two.iloc[:-1]].index])
ip = {}
for t in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == t].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.tz_convert("Asia/Tokyo")
    x["d"] = x["date"].dt.date
    days = sorted(x["d"].unique())
    prevc = float(x[x.d == days[-2]].close.iloc[-1])
    today = x[x.d == days[-1]]
    ip[t] = dict(day=str(days[-1]), prev_close_60m=r2(prevc), bars=[dict(jst=str(r.date.strftime("%H:%M")), high=r2((r.high / prevc - 1) * 100),
                 low=r2((r.low / prevc - 1) * 100), close=r2((r.close / prevc - 1) * 100)) for r in today.itertuples()])
out["intraday"] = ip
out["nt_proxy_1321_vs_1306"] = r2(((ip["1321.T"]["bars"][-1]["close"] + 100) / (ip["1306.T"]["bars"][-1]["close"] + 100) - 1) * 100)

# ---------- 3. Sensitivity to SOX: next-day Asian move after SOX <= -5% (3y)
sox = (px["^SOX"].dropna().pct_change() * 100).dropna()
sox = sox[sox.index >= START]
big = sox[sox <= -5]
rows = []
for d in big.index:
    nxt = {}
    for t in ["^N225", "^KS11", "^TWII", "8035.T", "6857.T"]:
        s2 = px[t].dropna()
        after = s2.index[s2.index > d]
        if len(after) == 0:
            continue
        a = after[0]
        i = s2.index.get_loc(a)
        nxt[t] = r2((s2.iloc[i] / s2.iloc[i - 1] - 1) * 100)
    rows.append(dict(sox_date=str(d.date()), sox=r2(sox[d]), **nxt))
out["after_sox_drop"] = dict(n=len(rows), rows=rows,
                             median={t: r2(np.nanmedian([r.get(t, np.nan) for r in rows[:-1]])) for t in ["^N225", "^KS11", "^TWII", "8035.T", "6857.T"]})

# ---------- 4. Kioxia vs AI peers today
tab = []
for t in ["285A.T", "6857.T", "8035.T", "9984.T", "4062.T", "000660.KS", "005930.KS", "2330.TW", "NVDA", "MU", "SNDK", "WDC", "STX"]:
    if t in snap:
        d = snap[t]
    else:
        s2 = px[t].dropna()
        d = dict(name=t, date=str(s2.index[-1].date()), d1=r2(s2.pct_change().iloc[-1] * 100), high_pct=None, d5=r2((s2.iloc[-1] / s2.iloc[-6] - 1) * 100))
    tab.append(dict(t=t, name=d["name"], date=d["date"], d1=d["d1"], high=d.get("high_pct"), d5=d.get("d5"), d21=d.get("d21"),
                    from_3y_high=d.get("from_3y_high")))
out["ai_table"] = tab

# ---------- 5. FX: yen and Asia FX on the day
out["fx"] = {t: snap[t] for t in ["JPY=X", "KRW=X", "TWD=X", "INR=X", "IDR=X", "CNY=X"] if t in snap}
# yen on Nikkei down days >= -0.5 while SOX <=-5 previous night: skip (small); yen 1m
out["usdjpy_21d"] = snap["JPY=X"]["d21"]

# ---------- 6. Hong Kong / China up vs Taiwan down; India
out["hk_vs_tw"] = dict(hsi=snap["^HSI"]["d1"], sse=snap["000001.SS"]["d1"], nifty=snap["^NSEI"]["d1"],
                       n_days_hsi_up_twii_le_minus4_3y=int(((rets["^HSI"] > 0) & (rets["^TWII"] <= -4)).iloc[:-1].sum()))

# ---------- 7. CME Nikkei futures vs cash; US futures at fetch time
out["nkd_vs_cash"] = dict(nkd=r2(px["NKD=F"].iloc[-1]), n225=r2(px["^N225"].iloc[-1]),
                          gap_pct=r2((px["NKD=F"].iloc[-1] / px["^N225"].iloc[-1] - 1) * 100))
us = {}
for t in ["^SOX", "NVDA", "^GSPC", "^NDX", "MU", "SNDK", "ORCL", "AVGO", "TSM", "NQ=F", "ES=F"]:
    s2 = px[t].dropna()
    us[t] = dict(date=str(s2.index[-1].date()), close=r2(s2.iloc[-1]), d1=r2(s2.pct_change().iloc[-1] * 100),
                 d5=r2((s2.iloc[-1] / s2.iloc[-6] - 1) * 100))
out["us"] = us

# ---------- 8. margin: buy shares change on 12/4 (crash day) vs history
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("9984", "ソフトバンクG"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("8035", "東京エレクトロン"),
                 ("5803", "フジクラ"), ("8411", "みずほFG"), ("8306", "三菱UFJ"), ("7974", "任天堂")]:
    x = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (x.pct_change() * 100).dropna()
    if len(ch) < 10:
        continue
    cur = float(ch.iloc[-1])
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(cur), n_days=len(ch) - 1,
                    n_as_big_up=int((ch.iloc[:-1] >= cur).sum()) if cur > 0 else None,
                    n_as_big_drop=int((ch.iloc[:-1] <= cur).sum()) if cur < 0 else None, first=str(ch.index[0].date()))
out["margin_1d"] = mg
# aggregate: all stocks buy_shs change on last day, value-weighted by buy value
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
cols = [c for c in ["buy_val", "buy_shs"] if c in ms.columns]
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()), cols=list(ms.columns),
                                n_up=int((a["buy_shs"] > b["buy_shs"].reindex(a.index)).sum()),
                                n_down=int((a["buy_shs"] < b["buy_shs"].reindex(a.index)).sum()))

json.dump(out, open("insights/data/analysis/asia_2026-12-07.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=0, default=str))
