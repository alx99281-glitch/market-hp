"""Japan & Asia edition 2026-12-29 (Tue): verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-29 10:13 UTC, manually triggered because the
scheduled data was from 04:01 UTC, i.e. before the Tokyo close). Open today: Tokyo, Korea, Taiwan, Hong Kong, Shanghai, India,
Singapore, Australia (reopened after 12/25-26), Indonesia, Malaysia, Thailand.
US 12/28 (Mon): Dow -0.11%, S&P500 -0.16%, Nasdaq -0.38% (reported), SOX +0.84% (data) - chips recovered late.
Reported today: Nikkei +808.54 to 60,755.81 (high close), TOPIX +40.05 to 3,956.62 (+1.02%), Prime 1,091 up / 413 down / 38 unch,
turnover 5.3732 trn yen, Advantest ~+185.54 and TEL ~+117.82 index points (Fisco/kabutan); constituents 175 up (+890.33) / 50 down (-81.79).
2026 'year-settlement' last trade date for Japanese stocks was 12/28 (T+2, settles 12/30); a 12/29 trade settles 1/4/2027.
daily-review/data/prices_jp.parquet ends 12/28, so constituent-level analysis today is limited to the reported breadth and
to the names carried in daily.parquet / margin_report.json (whose 'close' is the 12/29 close).
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-29")
PREV = pd.Timestamp("2026-12-28")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-29.json"
TOPIX = {"2026-12-25": 3910.96, "2026-12-28": 3916.57, "2026-12-29": 3956.62}
out = {}


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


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
jpx = jp.pivot_table(index="date", columns="ticker", values="close")
out["prices_jp_last_date"] = str(jp["date"].max().date())

idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合", "000300.SS": "CSI300",
       "^NSEI": "Nifty50", "^BSESN": "SENSEX", "^STI": "STI", "^JKSE": "インドネシア", "^KLSE": "マレーシア", "^SET.BK": "タイSET", "^AXJO": "ASX200",
       "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "2330.TW": "TSMC",
       "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "285A.T": "キオクシア", "4062.T": "イビデン", "9984.T": "ソフトバンクG",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット", "2558.T": "S&P500ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "CNY=X": "ドル人民元", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "CHF=X": "ドルスイスフラン", "DX-Y.NYB": "ドル指数", "AUDUSD=X": "豪ドル",
       "NKD=F": "CME日経先物", "ES=F": "S&P500先物", "NQ=F": "ナスダック100先物", "GC=F": "金先物", "SI=F": "銀先物", "PL=F": "プラチナ先物",
       "HG=F": "銅先物", "CL=F": "WTI", "BZ=F": "ブレント", "BTC-USD": "ビットコイン", "^VIX": "VIX", "^SOX": "SOX"}
snap = {}
for t, name in idx.items():
    if t not in px:
        continue
    s = px[t].dropna()
    if len(s) < 30:
        continue
    r = (s.pct_change() * 100).dropna()
    r = r[r.index >= START]
    h = r.iloc[:-1]
    cur = float(r.iloc[-1])
    sd = float(h.iloc[-250:].std())
    snap[t] = dict(name=name, last_date=str(s.index[-1].date()), prev_date=str(s.index[-2].date()), close=r2(s.iloc[-1]),
                   prev_close=r2(s.iloc[-2]), d1=r2(cur), prev_d1=r2(r.iloc[-2]), sigma=r2(cur / sd),
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
    if t in op and s.index[-1] in op[t].index and not np.isnan(op[t].get(s.index[-1], np.nan)):
        d = s.index[-1]
        snap[t].update(open_pct=r2((op[t].loc[d] / s.iloc[-2] - 1) * 100), high_pct=r2((hi[t].loc[d] / s.iloc[-2] - 1) * 100),
                       low_pct=r2((lo[t].loc[d] / s.iloc[-2] - 1) * 100), open_to_close=r2((s.iloc[-1] / op[t].loc[d] - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Chips: did today's rebound undo Monday's 'signed-into-law' sell-off? Compare 12/28 and 12/29 moves and the path from 12/19
chips = ["6857.T", "8035.T", "285A.T", "4062.T", "9984.T", "000660.KS", "005930.KS", "2330.TW", "^KS11", "^TWII", "^N225", "^HSI"]
rb = {}
for t in chips:
    s = px[t].dropna()
    base = s[s.index <= "2026-12-19"].iloc[-1]
    d0 = s[s.index < PREV].iloc[-1]   # last close before 12/28
    rb[t] = dict(name=idx[t], d_1228=r2((s.loc[PREV] / d0 - 1) * 100), d_1229=r2((s.loc[ASOF] / s.loc[PREV] - 1) * 100),
                 vs_pre_1228=r2((s.loc[ASOF] / d0 - 1) * 100), from_1219=r2((s.loc[ASOF] / base - 1) * 100))
out["chips_rebound"] = rb
# Tokyo chips vs same-day SK hynix (regression since 2023-09), today
skh = px["000660.KS"].dropna().pct_change() * 100
rel = {}
for t in ["6857.T", "8035.T", "285A.T", "4062.T"]:
    r = px[t].dropna().pct_change() * 100
    M = pd.DataFrame(dict(r=r, k=skh)).dropna()
    M = M[M.index >= START]
    H = M[M.index < ASOF]
    b = np.polyfit(H.k, H.r, 1)
    res = H.r - (b[0] * H.k + b[1])
    td = M.loc[ASOF]
    exp = b[0] * td.k + b[1]
    rel[t] = dict(beta=r2(b[0]), expected=r2(exp), actual=r2(td.r), resid=r2(td.r - exp),
                  resid_sigma=r2((td.r - exp) / float(res.iloc[-250:].std())), n=int(len(H)))
out["tokyo_vs_skhynix"] = rel
# Tokyo chips vs the previous US SOX session (12/28 SOX -> 12/29 Tokyo)
sox = px["^SOX"].dropna().pct_change() * 100
relsox = {}
for t in ["6857.T", "8035.T", "285A.T", "4062.T"]:
    s = px[t].dropna(); r = s.pct_change() * 100
    rows = []
    for d in r.index[r.index >= START]:
        prior = sox[sox.index < d]
        if len(prior) == 0:
            continue
        rows.append((d, r.loc[d], prior.iloc[-1]))
    M = pd.DataFrame(rows, columns=["d", "r", "x"]).set_index("d").dropna()
    H = M[M.index < ASOF]
    b = np.polyfit(H.x, H.r, 1)
    exp = b[0] * M.loc[ASOF].x + b[1]
    relsox[t] = dict(beta=r2(b[0]), sox_prev=r2(M.loc[ASOF].x), expected=r2(exp), actual=r2(M.loc[ASOF].r), resid=r2(M.loc[ASOF].r - exp))
out["tokyo_vs_sox_prev"] = relsox
# How often does KOSPI follow a <=-2% day with >=+1.9%? (since 2015)
k = px["^KS11"].dropna(); kr = (k.pct_change() * 100).dropna(); kr = kr[kr.index >= "2015-01-01"]
prev = kr.shift(1)
sel = kr[(prev <= -2.0) & (kr.index < ASOF)]
out["kospi_after_drop"] = dict(n_drop_days=int(((kr <= -2.0) & (kr.index < PREV)).sum()), n_next=int(len(sel)), n_next_ge_today=int((sel >= kr.loc[ASOF]).sum()),
                               median_next=r2(sel.median()), share_next_up=r2((sel > 0).mean() * 100))
tw = px["^TWII"].dropna(); twr = (tw.pct_change() * 100).dropna(); twr = twr[twr.index >= "2015-01-01"]
out["taiex_today"] = dict(d1=r2(twr.loc[ASOF]), n_ge=int((twr[twr.index < ASOF] >= twr.loc[ASOF]).sum()), n_hist=int((twr.index < ASOF).sum()),
                          n_ge_last250=int((twr[twr.index < ASOF].iloc[-250:] >= twr.loc[ASOF]).sum()))

# ---------- 2. Breadth and contribution: was the +808 yen a two-stock rally or broad? (reported values + 1306/1321 history)
n = px["^N225"].dropna(); nr = n.pct_change() * 100
chg = float(n.loc[ASOF] - n.loc[PREV])
top2 = 185.54 + 117.82
out["contrib"] = dict(n225_chg=r2(chg), n225_pct=r2(nr.loc[ASOF]), top2=r2(top2), top2_share=r2(top2 / chg * 100),
                      ex_top2_pct=r2((chg - top2) / n.loc[PREV] * 100), up_contrib=890.33, down_contrib=-81.79,
                      topix_pct=r2((TOPIX["2026-12-29"] / TOPIX["2026-12-28"] - 1) * 100),
                      nt_prev=round(float(n.loc[PREV]) / TOPIX["2026-12-28"], 3), nt_today=round(float(n.loc[ASOF]) / TOPIX["2026-12-29"], 3),
                      prime_up_share=r2(1091 / (1091 + 413 + 38) * 100), cons_up_share=r2(175 / 225 * 100))
# History: days with Nikkei >= +1.0% - constituent up-share distribution (prices_jp to 12/28) and the Nikkei-minus-1306 gap
cons = sorted(c for c in jpx.columns if c.endswith(".T") and not c.startswith(("13", "14", "15", "16")) and c not in ("2516.T", "2517.T"))
cr = jpx[cons].pct_change() * 100
cnt = cr.notna().sum(axis=1)
upshare = (cr > 0).sum(axis=1) / cnt * 100
t1306 = jpx["1306.T"].dropna()
x = intr[intr.ticker == "1306.T"].set_index("date").sort_index()
lastbar = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
t1306.loc[ASOF] = float(lastbar.close.iloc[-1])
tr = t1306.pct_change() * 100
B = pd.DataFrame(dict(up=upshare, n=nr, t=tr, cnt=cnt)).dropna()
B = B[(B.cnt >= 200) & (B.index >= START)]
big = B[B.n >= 1.0]
out["breadth_hist"] = dict(n_hist=int(len(B)), first=str(B.index[0].date()), last=str(B.index[-1].date()), n_up1=int(len(big)),
                           median_up_share=r2(big.up.median()), n_up_share_ge_today=int((big.up >= 175 / 225 * 100).sum()),
                           median_gap_n_minus_t=r2((big.n - big.t).median()))
G = pd.DataFrame(dict(n=nr, t=tr)).dropna()
G = G[G.index >= START]
H = G[G.index < ASOF]
td = G.loc[ASOF]
out["nt_gap"] = dict(etf1306_today=r2(td.t), gap=r2(td.n - td.t), n_hist=int(len(H)), n_n_ge_13_t_ge_1=int(((H.n >= 1.3) & (H.t >= 1.0)).sum()),
                     last_dates=[str(d.date()) for d in H[(H.n >= 1.3) & (H.t >= 1.0)].index][-6:])

# ---------- 3. Intraday: high close. Where did the gain come from (open gap vs session), and the 60-minute bars
bars = {}
for tk in ["1306.T", "1321.T"]:
    x = intr[intr.ticker == tk].set_index("date").sort_index()
    day = x[x.index.normalize() == pd.Timestamp(ASOF.date(), tz="UTC")]
    pc = float(jpx[tk].dropna().loc[PREV])
    bars[tk] = dict(prev_close=r2(pc), open_pct=r2((float(day.open.iloc[0]) / pc - 1) * 100),
                    high_pct=r2((float(day.high.max()) / pc - 1) * 100), low_pct=r2((float(day.low.min()) / pc - 1) * 100),
                    path=[[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2((float(v) / pc - 1) * 100)] for i, v in day.close.items()],
                    vol_day=int(day.volume.sum()))
    dv = x.groupby(x.index.normalize()).volume.sum()
    hist = dv[dv.index < pd.Timestamp(ASOF.date(), tz="UTC")]
    bars[tk]["vol_med20"] = int(hist.iloc[-20:].median())
    bars[tk]["vol_ratio_med20"] = r2(bars[tk]["vol_day"] / bars[tk]["vol_med20"] * 100)
    # volume share by bar
    bars[tk]["vol_share"] = [[(i + pd.Timedelta(hours=9)).strftime("%H:%M"), r2(v / day.volume.sum() * 100)] for i, v in day.volume.items()]
out["bars"] = bars
nkd = px["NKD=F"].dropna()
o = float(op["^N225"].loc[ASOF]); c = float(n.loc[ASOF]); p = float(n.loc[PREV])
out["session"] = dict(open=r2(o), open_gap=r2(o - p), open_gap_pct=r2((o / p - 1) * 100), open_to_close=r2(c - o), open_to_close_pct=r2((c / o - 1) * 100),
                      high=r2(hi["^N225"].loc[ASOF]), low=r2(lo["^N225"].loc[ASOF]), close=r2(c),
                      cme_prev=r2(nkd.loc[PREV]), cme_last=r2(nkd.iloc[-1]), cme_last_date=str(nkd.index[-1].date()), cme_gap_to_close=r2(nkd.iloc[-1] - c))
# High-close days: how often does the Nikkei close within 0.05% of its high with a gain >= 1%, and what happened next day (since 2005)
NH = pd.DataFrame(dict(c=px["^N225"], h=hi["^N225"], l=lo["^N225"])).dropna()
NH = NH[NH.index >= "2005-01-01"]
NH["r"] = NH.c.pct_change() * 100
NH["next"] = NH.r.shift(-1)
NH["hc"] = (NH.h - NH.c) / NH.c * 100 <= 0.05
hc = NH[(NH.hc) & (NH.r >= 1.0) & (NH.index < ASOF)]
out["high_close"] = dict(today_high=r2(NH.h.loc[ASOF]), today_close=r2(NH.c.loc[ASOF]), n=int(len(hc)), next_median=r2(hc.next.median()),
                         next_up_share=r2((hc.next > 0).mean() * 100), first=str(NH.index[0].date()))
# Yen: Nikkei vs yen sensitivity (same day, last 250 days)
jy = px["JPY=X"].dropna()
Y = pd.DataFrame(dict(y=jy.pct_change() * 100, n=nr)).dropna()
Hh = Y[Y.index < ASOF].iloc[-250:]
b = np.polyfit(Hh.y, Hh.n, 1)
yd = float(Y.loc[ASOF].y)
prior = jy[jy.index < ASOF]
higher = prior[prior >= jy.iloc[-1]]
out["yen"] = dict(last=r2(jy.iloc[-1]), d1=r2(yd), beta_250=r2(b[0]), corr_250=r2(Hh.y.corr(Hh.n)), n225_expected=r2(b[0] * yd + b[1]),
                  last_higher_date=str(higher.index[-1].date()) if len(higher) else None,
                  max_2026=r2(jy[jy.index.year == 2026].max()), max_2026_date=str(jy[jy.index.year == 2026].idxmax().date()))

# ---------- 4. Asia cross-section: who recovered Monday's loss? + currencies
asia = {}
for t in ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^SET.BK", "^AXJO"]:
    if t not in snap: continue
    s = px[t].dropna()
    asia[t] = dict(name=idx[t], d1=snap[t]["d1"], sigma=snap[t]["sigma"], prev_d1=snap[t]["prev_d1"], prev_date=snap[t]["prev_date"],
                   d21=snap[t]["d21"], ytd=r2((s.iloc[-1] / s[s.index.year == 2025].iloc[-1] - 1) * 100))
out["asia"] = asia
cur = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "INR=X", "IDR=X", "AUDUSD=X", "DX-Y.NYB", "CNY=X"]:
    s = px[t].dropna()
    cur[t] = dict(name=idx[t], last=round(float(s.iloc[-1]), 4), d1=snap[t]["d1"], sigma=snap[t]["sigma"], d21=snap[t]["d21"],
                  same_as_prev_days=int((s.iloc[-8:-1].diff().iloc[1:] == 0).sum()))
out["fx"] = cur
idr = px["IDR=X"].dropna()
out["idr"] = dict(last=r2(idr.iloc[-1]), prior_max=r2(idr.iloc[:-1].max()), prior_max_date=str(idr.iloc[:-1].idxmax().date()), first=str(idr.index[0].date()))
# metals
met = {}
for t in ["GC=F", "SI=F", "PL=F", "HG=F", "CL=F", "BTC-USD", "ES=F", "NQ=F", "^VIX"]:
    met[t] = dict(name=idx[t], last=snap[t]["close"], d1=snap[t]["d1"], sigma=snap[t]["sigma"], n_abs_ge=snap[t]["n_abs_ge_today"],
                  n_hist=snap[t]["n_hist"], d21=snap[t]["d21"], last_date=snap[t]["last_date"])
out["risk"] = met
pl = px["PL=F"].dropna(); plr = (pl.pct_change() * 100).dropna()
out["platinum"] = dict(n_ge_since_2000=int((plr[(plr.index >= "2000-01-01") & (plr.index < ASOF)] >= plr.iloc[-1]).sum()),
                       last_ge=str(plr[(plr.index < ASOF) & (plr >= plr.iloc[-1])].index[-1].date()))

# ---------- 5. Margin around the year-settlement deadline (12/28 application day = last 2026-settlement trade date)
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
ms["code"] = ms["code"].astype(str)
dates = sorted(ms.date.unique())
mh = []
for i in range(max(1, len(dates) - 8), len(dates)):
    a = ms[ms.date == dates[i]].set_index("code")
    b_ = ms[ms.date == dates[i - 1]].set_index("code").reindex(a.index)
    mh.append([str(pd.Timestamp(dates[i]).date()), int((a.buy_shs > b_.buy_shs).sum()), int((a.buy_shs < b_.buy_shs).sum()),
               r2((a.buy_shs.sum() / b_.buy_shs.sum() - 1) * 100), r2((a.buy_val.sum() / b_.buy_val.sum() - 1) * 100),
               r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
# Constituents: margin buy change on each application day by the buyers' estimated P&L (cost from the previous day's buy_val/buy_shs vs that day's close)
buckets = {}
for d in dates[-6:]:
    d = pd.Timestamp(d)
    i = dates.index(np.datetime64(d)) if np.datetime64(d) in dates else None
    di = [pd.Timestamp(x) for x in dates].index(d)
    dp = pd.Timestamp(dates[di - 1])
    a = ms[ms.date == d].set_index("code"); bb = ms[ms.date == dp].set_index("code")
    rows = []
    for t in cons:
        cd = t.replace(".T", "") + "0"
        if cd not in a.index or cd not in bb.index or d not in jpx.index:
            continue
        cost = bb.loc[cd, "buy_val"] / bb.loc[cd, "buy_shs"] if bb.loc[cd, "buy_shs"] > 0 else np.nan
        cl = jpx[t].get(d)
        if np.isnan(cost) or cl is None or np.isnan(cl) or bb.loc[cd, "buy_shs"] <= 0:
            continue
        rows.append(dict(t=t, pnl=(cl / cost - 1) * 100, chg=(a.loc[cd, "buy_shs"] / bb.loc[cd, "buy_shs"] - 1) * 100, val=bb.loc[cd, "buy_val"]))
    R = pd.DataFrame(rows)
    if R.empty:
        continue
    R["grp"] = pd.cut(R.pnl, [-1000, -20, -5, 5, 1000], labels=["損-20%超", "損-5〜-20%", "±5%", "益5%超"])
    g = R.groupby("grp", observed=True).apply(lambda z: pd.Series(dict(n=len(z), med=z.chg.median(), wavg=np.average(z.chg, weights=z.val))))
    buckets[str(d.date())] = {str(k_): dict(n=int(v.n), median_chg=r2(v.med), wavg_chg=r2(v.wavg)) for k_, v in g.iterrows()}
out["margin_pnl_buckets"] = buckets
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"]] for x in mr["top"]]
# today's move of the top margin names (close in margin_report is 12/29; prices_jp has 12/28)
mm = {}
for x in mr["top"]:
    t = x["code"] + ".T"
    base = None
    if t in jpx and PREV in jpx[t].dropna().index:
        base = jpx[t].loc[PREV]
    elif t in px and PREV in px[t].dropna().index:
        base = px[t].loc[PREV]
    if base is not None:
        mm[x["name"]] = r2((x["close"] / base - 1) * 100)
out["top_margin_names_d1"] = mm
out["margin_top_agg"] = mr["top_agg"]
out["margin_total"] = {k_: v_ for k_, v_ in mr["total"].items() if not k_.startswith("series")}

# ---------- 6. Last session of the year (大納会): Nikkei last-session return and the last 2 sessions, 2000-2025
ye = []
for y in range(2000, 2026):
    s = n[n.index.year == y]
    if len(s) < 3:
        continue
    ye.append([y, r2((s.iloc[-1] / s.iloc[-2] - 1) * 100), r2((s.iloc[-2] / s.iloc[-3] - 1) * 100)])
Y = pd.DataFrame(ye, columns=["y", "last", "second_last"])
out["year_end"] = dict(n=len(Y), last_pos=int((Y["last"] > 0).sum()), last_median=r2(Y["last"].median()),
                       second_last_pos=int((Y.second_last > 0).sum()), after_2nd_up_ge1=[[a, b] for a, b, c in ye if c is not None and c >= 1.0],
                       rows=ye)
n25 = n[n.index.year == 2025].iloc[-1]
s26 = n[n.index.year == 2026]
out["year_end"].update(ytd_2026=r2((n.loc[ASOF] / n25 - 1) * 100), n25_close=r2(n25), high_2026=r2(s26.max()), high_2026_date=str(s26.idxmax().date()),
                       from_high=r2((n.loc[ASOF] / s26.max() - 1) * 100))

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
for k_, v_ in out.items():
    print(k_, json.dumps(v_, ensure_ascii=False, default=str)[:2500])
