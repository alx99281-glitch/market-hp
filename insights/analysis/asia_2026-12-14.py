"""Japan & Asia edition 2026-12-14: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-14 10:12 UTC, manually triggered, after the Asian closes)
and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + sector ETFs; last date 2026-12-11, does NOT include 12/14).
Reported values (TOPIX close, prime breadth, contributions, turnover, JGB yield, Tankan) are cited in the edition JSON, not computed.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-14")
PREV = pd.Timestamp("2026-12-11")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-14.json"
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


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def rets(t):
    s = px[t].dropna()
    r = (s.pct_change() * 100).dropna()
    return s, r[r.index >= START]


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバレッジ", "1357.T": "日経ダブルインバース", "2558.T": "S&P500ETF(東証)", "JPY=X": "ドル円", "KRW=X": "ドルウォン",
       "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元", "NKD=F": "CME日経先物",
       "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "BTC-USD": "ビットコイン", "GC=F": "金先物", "NVDA": "エヌビディア",
       "^SOX": "SOX指数", "MU": "マイクロン", "SNDK": "サンディスク", "AVGO": "ブロードコム", "TSM": "TSMC ADR", "^GSPC": "S&P500",
       "^TNX": "米10年金利", "^VIX": "VIX", "CL=F": "WTI原油", "BZ=F": "ブレント原油", "JETS": "米航空株ETF", "XLE": "米エネルギー",
       "^OVX": "原油ボラ"}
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

# ---------- 1. Asia: how much of Friday's drop came back (retrace) and the mirror image of 12/11
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^SET.BK", "^AXJO"]
RA = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in asia})
RA = RA[RA.index >= START]
rows = []
for c in asia:
    a, b = RA[c].get(PREV), RA[c].get(ASOF)
    s = px[c].dropna()
    lvl = s.loc[:PREV]
    retr = None
    if a is not None and b is not None and not np.isnan(a) and not np.isnan(b) and a < 0:
        # share of 12/11 loss (in index points) recovered on 12/14
        p0 = s.loc[:PREV].iloc[-2]; p1 = s.loc[PREV]; p2 = s.loc[ASOF]
        retr = (p2 - p1) / (p0 - p1) * 100
    rows.append(dict(t=c, name=idx[c], d_prev=r2(a), d_today=r2(b), sigma=snap[c]["sigma"] if c in snap else None, retrace_pct=r2(retr)))
out["asia_two_days"] = rows
both = RA.loc[[PREV, ASOF]].T.dropna()
out["cross_corr_prev_vs_today"] = r2(both[PREV].corr(both[ASOF]))
# Past triple-drop days (N225, KOSPI, TWII all <= -3%): next-day retrace of Nikkei and how India moved
tri = RA[["^N225", "^KS11", "^TWII"]].dropna()
cases = tri[(tri <= -3).all(axis=1) & (tri.index < ASOF)]
hist = []
for d in cases.index:
    row = [str(d.date())]
    for c in ["^N225", "^KS11", "^TWII", "^NSEI"]:
        s = px[c].dropna()
        if d not in s.index:
            row += [None, None]; continue
        i = s.index.get_loc(d)
        if i + 1 >= len(s):
            row += [None, None]; continue
        dn = s.iloc[i] - s.iloc[i - 1]
        up = s.iloc[i + 1] - s.iloc[i]
        row += [r2((s.iloc[i + 1] / s.iloc[i] - 1) * 100), r2(-up / dn * 100) if dn < 0 else None]
    hist.append(row)
out["triple_drop_next_day"] = dict(cols=["date", "n225_next", "n225_retrace", "kospi_next", "kospi_retrace", "twii_next", "twii_retrace", "nifty_next", "nifty_retrace"], rows=hist)
H = pd.DataFrame(hist, columns=out["triple_drop_next_day"]["cols"]).set_index("date")
H0 = H.drop(index=[str(PREV.date())], errors="ignore")
out["triple_drop_summary"] = dict(n_excl_today=int(len(H0)), n225_next_median=r2(H0.n225_next.median()), n225_retrace_median=r2(H0.n225_retrace.median()),
                                  n225_next_up=int((H0.n225_next > 0).sum()), kospi_retrace_median=r2(H0.kospi_retrace.median()),
                                  twii_retrace_median=r2(H0.twii_retrace.median()),
                                  n225_retrace_ge_today=int((H0.n225_retrace >= H.loc[str(PREV.date()), "n225_retrace"]).sum()),
                                  twii_retrace_le_today=int((H0.twii_retrace <= H.loc[str(PREV.date()), "twii_retrace"]).sum()),
                                  today=H.loc[str(PREV.date())].to_dict())
w = RA.iloc[-61:-1]
out["corr60_with_n225"] = {c: r2(w[c].corr(w["^N225"])) for c in asia if c != "^N225"}

# ---------- 2. CME already priced the rebound: Nikkei close vs CME at Friday US close
n225 = px["^N225"]
pc = float(n225.loc[PREV])
nkd = px["NKD=F"].dropna()
out["n225_day"] = dict(prev_close=r2(pc), open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]),
                       close=r2(n225.loc[ASOF]), chg=r2(n225.loc[ASOF] - pc), open_pct=snap["^N225"]["open_pct"], high_pct=snap["^N225"]["high_pct"],
                       low_pct=snap["^N225"]["low_pct"], cme_fri_us_close=r2(nkd.loc[PREV]), cme_gap_vs_cash=r2(nkd.loc[PREV] - pc),
                       cme_gap_pct=r2((nkd.loc[PREV] / pc - 1) * 100), close_vs_cme_fri=r2(n225.loc[ASOF] - nkd.loc[PREV]),
                       cme_now=r2(nkd.iloc[-1]), cme_now_date=str(nkd.index[-1].date()))
# history: |Nikkei close - prior CME| vs |CME gap| -> how often the cash close lands within 0.1% of CME level when the gap is >= +1.5%
N = pd.DataFrame(dict(n=n225, c=nkd)).dropna()
N["c_prev"] = N.c.shift(1); N["n_prev"] = N.n.shift(1)
N = N[N.index >= START].dropna()
N["gap"] = (N.c_prev / N.n_prev - 1) * 100
N["ret"] = (N.n / N.n_prev - 1) * 100
N["follow"] = N.ret - N.gap
g = N[(N.gap >= 1.5) & (N.index < ASOF)]
out["cme_gap_up_history"] = dict(n=int(len(g)), median_ret=r2(g.ret.median()), median_follow=r2(g.follow.median()),
                                 close_above_cme=int((g.follow > 0).sum()), today_gap=r2(N.gap.iloc[-1]), today_ret=r2(N.ret.iloc[-1]),
                                 today_follow=r2(N.follow.iloc[-1]))
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    pcl = float(b[dd == PREV].close.iloc[-1])
    bd = b[dd == ASOF]
    path = [[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pcl - 1) * 100), r2((r.high / pcl - 1) * 100),
             r2((r.close / pcl - 1) * 100), int(r.volume)] for i, r in bd.iterrows()]
    total = path[-1][3]
    dayhi = max(p[2] for p in path)
    bars[t] = dict(prev_close_lastbar=pcl, path=path, close_last_bar=total, share_first_hour=r2(path[0][3] / total * 100),
                   day_high_pct=dayhi, giveback_from_high=r2(dayhi - total))
    x = b[loc.hour >= 10].groupby(dd[loc.hour >= 10]).volume.sum()
    v = b.groupby(dd).volume.sum()
    bars[t]["vol_ex9_vs_20d_median"] = r2(x.iloc[-1] / x.iloc[-21:-1].median())
    bars[t]["vol_day_vs_20d_median"] = r2(v.iloc[-1] / v.iloc[-21:-1].median())
    bars[t]["vol_day_rank_low_in_60"] = int((v.iloc[-61:-1] < v.iloc[-1]).sum())
    bars[t]["vol_prev_vs_20d_median"] = r2(v.loc[PREV] / v.iloc[-22:-2].median())
out["bars"] = bars
# NT ratio with reported TOPIX
topix = {"2026-12-11": 3779.24, "2026-12-14": 3815.36}
out["nt"] = dict(today=round(float(n225.loc[ASOF]) / topix["2026-12-14"], 3), prev=round(pc / topix["2026-12-11"], 3),
                 topix_d1=r2((topix["2026-12-14"] / topix["2026-12-11"] - 1) * 100))
out["nt"]["n225_minus_topix"] = r2(snap["^N225"]["d1"] - out["nt"]["topix_d1"])
# history of the gap between 1321 (Nikkei ETF) and 1306 (TOPIX ETF) on Nikkei up days >= 1.5%
e = (jpc["1321.T"].pct_change() - jpc["1306.T"].pct_change()) * 100
nk = jpc["1321.T"].pct_change() * 100
ups = e[(nk >= 1.5) & (e.index >= START)]
out["etf_gap_on_up_days"] = dict(n=int(len(ups)), median_gap=r2(ups.median()), n_gap_ge_today=int((ups >= out["nt"]["n225_minus_topix"]).sum()),
                                 all_days_n_ge_today=int((e[e.index >= START] >= out["nt"]["n225_minus_topix"]).sum()), all_days_n=int(e[e.index >= START].notna().sum()))
chg = float(n225.loc[ASOF] - pc)
out["contrib"] = dict(n225_chg=r2(chg), top2_reported=418.0, rest=r2(chg - 418.0), top2_share_pct=r2(418.0 / chg * 100))

# ---------- 3. Japan chips vs Friday's SOX (alpha/beta on prior US session)
s_sox, r_sox = rets("^SOX")
pairs = {}
for t in ["8035.T", "6857.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW"]:
    s, r = rets(t)
    mp = {}
    for d in r.index:
        u = r_sox.index[r_sox.index < d]
        if len(u):
            mp[d] = float(r_sox.loc[u[-1]])
    A = pd.DataFrame(dict(y=r, x=pd.Series(mp))).dropna()
    fit = A.iloc[-251:-1]
    beta = float(np.cov(fit.y, fit.x)[0, 1] / fit.x.var())
    alpha = float(fit.y.mean() - beta * fit.x.mean())
    rs = A.y - (alpha + beta * A.x)
    rsd = float(rs.iloc[-251:-1].std())
    pairs[t] = dict(name=idx[t], date=str(A.index[-1].date()), d1=r2(A.y.iloc[-1]), sox_prev=r2(A.x.iloc[-1]), beta=r2(beta),
                    expected=r2(alpha + beta * A.x.iloc[-1]), resid=r2(rs.iloc[-1]), resid_sigma=r2(rs.iloc[-1] / rsd),
                    two_day=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), from_3y_high=snap[t]["from_3y_high"])
out["chips_vs_sox"] = pairs
# Nikkei vs S&P500/NDX prior session
for us in ["^GSPC", "^NDX"]:
    s_u, r_u = rets(us)
    s_n, r_n = rets("^N225")
    mp = {}
    for d in r_n.index:
        u = r_u.index[r_u.index < d]
        if len(u):
            mp[d] = float(r_u.loc[u[-1]])
    A = pd.DataFrame(dict(n=r_n, u=pd.Series(mp))).dropna()
    fit = A.iloc[-251:-1]
    beta = float(np.cov(fit.n, fit.u)[0, 1] / fit.u.var())
    alpha = float(fit.n.mean() - beta * fit.u.mean())
    out[f"n225_vs_{us}_prev"] = dict(beta=r2(beta), expected=r2(alpha + beta * A.u.iloc[-1]), actual=r2(A.n.iloc[-1]), us_prev=r2(A.u.iloc[-1]))

# ---------- 4. Oil plunge on Friday
for t in ["CL=F", "BZ=F", "JETS", "XLE", "^OVX"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    rr = r[r.index >= "2016-01-01"]
    out.setdefault("oil", {})[t] = dict(name=idx[t], dates=[str(x.date()) for x in s.index[-3:]], closes=[r2(x) for x in s.iloc[-3:]],
                                        d1_fri=r2(r.loc[PREV]) if PREV in r.index else None,
                                        sigma_fri=r2(r.loc[PREV] / rr[rr.index < PREV].iloc[-250:].std()) if PREV in r.index else None,
                                        n_as_big_since2016=int((rr[rr.index < PREV] <= r.loc[PREV]).sum()) if PREV in r.index and r.loc[PREV] < 0 else None,
                                        d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
# Last 5 sessions JP sector ETF (prices_jp through 12/11 only) for energy (1618) / transport? skip; report 12/11 oil-linked names
for t, nm in [("9201.T", "日本航空"), ("9202.T", "ANA"), ("5019.T", "出光興産"), ("1605.T", "INPEX"), ("5020.T", "ENEOS"), ("8766.T", "東京海上"),
              ("8725.T", "MS&AD"), ("8630.T", "SOMPO")]:
    if t in jpc:
        s = jpc[t].dropna()
        out.setdefault("jp_names_to_1211", {})[t] = dict(name=nm, last=str(s.index[-1].date()), d1=r2((s.iloc[-1] / s.iloc[-2] - 1) * 100),
                                                         d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))

# ---------- 5. Yen / J-REIT / JGB ETF on the Tankan day
s3 = px["JPY=X"].dropna()
s3 = s3[s3.index >= START]
out["usdjpy_level"] = dict(today=r2(s3.iloc[-1]), d1=snap["JPY=X"]["d1"], n_days_higher_3y=int((s3.iloc[:-1] > s3.iloc[-1]).sum()), max_3y=r2(s3.max()),
                           max_date=str(s3.idxmax().date()), d21=snap["JPY=X"]["d21"])
s_j, r_j = rets("JPY=X")
s_n, r_n = rets("^N225")
J = pd.DataFrame(dict(n=r_n, j=r_j)).dropna()
J["n_prev"] = J.n.shift(1)
rb = J[(J.n_prev <= -3) & (J.n > 0) & (J.index < ASOF)]
out["yen_on_rebound_days"] = dict(n=int(len(rb)), yen_weaker=int((rb.j > 0).sum()), median=r2(rb.j.median()))
for t in ["1343.T", "2510.T", "1489.T", "2516.T", "1570.T", "1357.T", "3350.T"]:
    s, r = rets(t)
    out.setdefault("etfs_today", {})[t] = dict(name=idx[t], d1=snap[t]["d1"], sigma=snap[t]["sigma"], n_as_big_3y=snap[t]["n_as_big_3y"], prev_d1=snap[t]["prev_d1"])
# J-REIT: up >= 2% days, what Nikkei did
s, r = rets("1343.T")
big = r[(r >= 2.0) & (r.index < ASOF)]
out["jreit_big_up"] = dict(n_3y=int(len(big)), last=[str(d.date()) for d in big.index[-5:]], same_day_n225=[r2(r_n.get(d)) for d in big.index[-5:]])

# ---------- 6. Korea: KOSPI vs Kosdaq not in data; SK hynix vs Samsung (reported buyback)
out["korea"] = {t: snap[t] for t in ["^KS11", "000660.KS", "005930.KS", "KRW=X"] if t in snap}

# ---------- 7. Margin: crash-day (12/11 application) buy-balance changes
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
bb = b["buy_shs"].reindex(a.index)
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()), n_up=int((a["buy_shs"] > bb).sum()), n_down=int((a["buy_shs"] < bb).sum()))
# same counts for prior days to compare (crash days 12/7? 12/9?)
dates = sorted(ms.date.unique())[-8:]
hist = []
for i in range(1, len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    n225d = r2(RA["^N225"].get(pd.Timestamp(dates[i])))
    hist.append([str(pd.Timestamp(dates[i]).date()), int((x > y).sum()), int((x < y).sum()), n225d])
out["margin_breadth_hist"] = hist
mg = {}
for code, nm in [("8035", "東京エレクトロン"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("9984", "ソフトバンクG"),
                 ("5803", "フジクラ"), ("9983", "ファーストリテ"), ("8411", "みずほFG"), ("8316", "三井住友FG"), ("8306", "三菱UFJ"), ("7974", "任天堂")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (xx.pct_change() * 100).dropna()
    if len(ch) < 5:
        continue
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(ch.iloc[-1]), chg_5d=r2((xx.iloc[-1] / xx.iloc[-6] - 1) * 100))
out["margin_1d"] = mg

out["us_prev"] = {t: snap[t] for t in ["NVDA", "^SOX", "MU", "SNDK", "AVGO", "TSM", "^GSPC", "NQ=F", "ES=F", "^TNX", "^VIX", "NKD=F"] if t in snap}

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
