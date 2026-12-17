"""Japan & Asia edition 2026-12-17: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-17 10:18 UTC, manually triggered, after the Asian closes
except India) and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + TOPIX-17 sector ETFs; last date 12/16, so 12/17
constituent breadth / sectors are NOT computed here and are cited from reports in the edition JSON).
Reported values (TOPIX, contributions, Prime breadth, sector ranking, Korea/Taiwan flows, JGB yields) are cited in the edition JSON.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-17")
PREV = pd.Timestamp("2026-12-16")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-17.json"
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
out["prices_jp_last_date"] = str(pd.to_datetime(jp["date"]).max().date())


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^AXJO": "ASX200", "^NSEI": "Nifty50",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン",
       "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "AUDUSD=X": "豪ドル", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "GC=F": "金先物"}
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
                   n_abs_ge_today=int((h.abs() >= abs(cur)).sum()), n_hist=int(len(h)),
                   open_pct=r2((oo / prev - 1) * 100), high_pct=r2((hh / prev - 1) * 100), low_pct=r2((ll / prev - 1) * 100),
                   d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100), d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Nikkei +2.99%, closed at the high: how rare, and what happened next
n = px["^N225"].dropna()
nr = n.pct_change() * 100
F = pd.DataFrame(dict(ret=nr, hi=(hi["^N225"].reindex(n.index) / n.shift(1) - 1) * 100,
                      lo=(lo["^N225"].reindex(n.index) / n.shift(1) - 1) * 100, nxt=nr.shift(-1),
                      nxt5=(n.shift(-5) / n - 1) * 100)).dropna(subset=["ret"])
F = F[F.index >= START]
F["close_at_high"] = (F.hi - F.ret).abs() < 0.05
t = F.loc[ASOF]
hist = F[F.index < ASOF]
big = hist[hist.ret >= 2.5]
out["n225_bigup"] = dict(today=r2(t.ret), close_at_high=bool(t.close_at_high), n_hist=int(len(hist)),
                         n_ge_today=int((hist.ret >= t.ret).sum()), last_ge=[str(d.date()) for d in hist[hist.ret >= t.ret].index[-5:]],
                         n_ge25=int(len(big)), n_ge25_close_at_high=int(big.close_at_high.sum()),
                         ge25_next_median=r2(big.nxt.median()), ge25_next_up=int((big.nxt > 0).sum()), ge25_next_n=int(big.nxt.notna().sum()),
                         ge25_next5_median=r2(big.nxt5.median()), ge25_next5_up=int((big.nxt5 > 0).sum()), ge25_next5_n=int(big.nxt5.notna().sum()),
                         ge25_dates_last=[[str(d.date()), r2(r.ret), r2(r.nxt)] for d, r in big.iloc[-8:].iterrows()])
# Two-day pattern: yesterday intraday low <= -2% and close > -0.5%, then today >= +2.5%
F["prev_lo"] = F.lo.shift(1)
F["prev_ret"] = F.ret.shift(1)
pat = F[(F.prev_lo <= -2) & (F.prev_ret >= -0.5) & (F.ret >= 2) & (F.index < ASOF)]
out["n225_v_then_up"] = dict(n=int(len(pat)), rows=[[str(d.date()), r2(r.prev_lo), r2(r.prev_ret), r2(r.ret), r2(r.nxt)] for d, r in pat.iterrows()])

# ---------- 2. SOX +6% overnight -> Asian response. Map each US date to the next Asian trading date of each index.
sox = px["^SOX"].dropna()
soxr = (sox.pct_change() * 100)
soxr = soxr[soxr.index >= START]
resp = {}
asia_chip = {"^N225": "日経平均", "^TWII": "台湾加権", "^KS11": "KOSPI", "^HSI": "ハンセン", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン",
             "2330.TW": "TSMC", "000660.KS": "SKハイニックス", "005930.KS": "サムスン電子", "285A.T": "キオクシア"}
big_sox = soxr[(soxr >= 4)]
out["sox_today"] = dict(us_date=str(soxr.index[-1].date()), sox_d1=r2(soxr.iloc[-1]), n_ge4_hist=int((big_sox.index < soxr.index[-1]).sum()),
                        n_ge_today=int((soxr.iloc[:-1] >= soxr.iloc[-1]).sum()), n_hist=int(len(soxr) - 1))
for tk, nm_ in asia_chip.items():
    s = px[tk].dropna()
    rr = s.pct_change() * 100
    vals = []
    for d in big_sox.index:
        nxt_d = rr.index[rr.index > d]
        if len(nxt_d) == 0:
            continue
        dd = nxt_d[0]
        if (dd - d).days > 4:
            continue
        vals.append((d, dd, float(rr.loc[dd]), float(big_sox.loc[d])))
    V = pd.DataFrame(vals, columns=["us", "asia", "ret", "sox"]).set_index("us")
    hv = V[V.asia < ASOF]
    today_v = V[V.asia == ASOF]
    beta = (hv.ret / hv.sox)
    resp[tk] = dict(name=nm_, n=int(len(hv)), median=r2(hv.ret.median()), up=int((hv.ret > 0).sum()),
                    median_ratio_to_sox=r2(beta.median()), today=r2(today_v.ret.iloc[0]) if len(today_v) else None,
                    today_ratio=r2(today_v.ret.iloc[0] / today_v.sox.iloc[0]) if len(today_v) else None,
                    n_ge_today=int((hv.ret >= today_v.ret.iloc[0]).sum()) if len(today_v) else None)
out["sox_response"] = resp

# ---------- 3. Index vs broad: 1321 (Nikkei ETF) vs 1306 (TOPIX ETF) from 60m bars; time-of-day
bars = {}
daily_last = {}
for tk in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == tk].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    dl = b.groupby(dd).close.last()
    daily_last[tk] = dl
    pcl = float(dl.loc[PREV])
    bd = b[dd == ASOF]
    path = [[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.open / pcl - 1) * 100), r2((r.low / pcl - 1) * 100), r2((r.high / pcl - 1) * 100),
             r2((r.close / pcl - 1) * 100), int(r.volume)] for i, r in bd.iterrows()]
    first_close = path[0][4]
    close_last = path[-1][4]
    bars[tk] = dict(path=path, open=path[0][1], first_bar_close=first_close, close_last=close_last, day_low=min(p[2] for p in path),
                    day_high=max(p[3] for p in path), share_by_first_bar=r2(first_close / close_last * 100) if close_last else None,
                    share_by_open=r2(path[0][1] / close_last * 100) if close_last else None)
    # history: share of the day's gain made by the open, on days with gain >= 2%
    rows = []
    for d in dl.index[1:]:
        x = b[dd == d]
        if not len(x):
            continue
        pc = dl.shift(1).loc[d]
        ret = (x.close.iloc[-1] / pc - 1) * 100
        o = (x.open.iloc[0] / pc - 1) * 100
        rows.append((d, ret, o))
    Hh = pd.DataFrame(rows, columns=["d", "ret", "open"]).set_index("d")
    up = Hh[(Hh.ret >= 2) & (Hh.index < ASOF)]
    bars[tk]["hist_up2"] = dict(n=int(len(up)), median_open_share=r2((up.open / up.ret).median() * 100),
                                n_after_open_ge_today=int(((up.ret - up.open) >= (close_last - path[0][1])).sum()))
out["bars"] = bars
NT = pd.DataFrame(dict(a=daily_last["1321.T"].pct_change() * 100, b=daily_last["1306.T"].pct_change() * 100)).dropna()
NT["d"] = NT.a - NT.b
td = NT.loc[ASOF]
hh = NT[NT.index < ASOF]
out["etf_gap"] = dict(etf1321=r2(td.a), etf1306=r2(td.b), gap=r2(td.d), n=int(len(hh)), n_ge_today=int((hh.d >= td.d).sum()),
                      n_ge_today_when_up2=int(((hh.d >= td.d) & (hh.a >= 2)).sum()), first=str(NT.index[0].date()),
                      last_ge=[str(d.date()) for d in hh[hh.d >= td.d].index[-4:]])
topix = {"2026-12-16": 3748.34, "2026-12-17": 3815.97}  # reported
out["nt"] = dict(topix_d1=r2((topix["2026-12-17"] / topix["2026-12-16"] - 1) * 100),
                 nt_today=round(float(n.loc[ASOF]) / topix["2026-12-17"], 3), nt_prev=round(float(n.loc[PREV]) / topix["2026-12-16"], 3))
contrib = {"アドバンテスト": 458, "ソフトバンクG": 342}  # reported (Fisco), approx yen
out["contrib_share"] = dict(two_names=sum(contrib.values()), n225_chg=r2(n.loc[ASOF] - n.loc[PREV]),
                            share_pct=r2(sum(contrib.values()) / (n.loc[ASOF] - n.loc[PREV]) * 100),
                            ex_two_pct=r2((n.loc[ASOF] - sum(contrib.values())) / n.loc[PREV] * 100 - 100))

# ---------- 4. Asia divergence: chips up, Hong Kong/China down
A = pd.DataFrame({k: px[k].pct_change() * 100 for k in ["^N225", "^TWII", "^KS11", "^HSI", "000001.SS", "^STI"]}).dropna()
A = A[A.index >= START]
cond = (A["^N225"] >= 2) & (A["^TWII"] >= 2) & (A["^KS11"] >= 2)
hh = A[cond & (A.index < ASOF)]
out["asia_three_up2"] = dict(n=int(len(hh)), hsi_median=r2(hh["^HSI"].median()), hsi_down=int((hh["^HSI"] < 0).sum()),
                             sti_median=r2(hh["^STI"].median()), sti_down=int((hh["^STI"] < 0).sum()),
                             rows=[[str(d.date())] + [r2(v) for v in r.values] for d, r in hh.iloc[-8:].iterrows()], cols=list(A.columns))
c60 = A[A.index > ASOF - pd.Timedelta(days=90)]
out["corr_60d_with_hsi"] = {k: r2(c60[k].corr(c60["^HSI"])) for k in ["^N225", "^TWII", "^KS11"]}
h = px["^HSI"].dropna()
h3 = h[h.index >= pd.Timestamp("2026-01-01")]
out["hsi_ytd"] = dict(close=r2(h.iloc[-1]), min_close_2026=r2(h3.min()), min_close_date=str(h3.idxmin().date()),
                      low_today=r2(lo["^HSI"].loc[ASOF]), min_low_2026_before=r2(lo["^HSI"][(lo.index >= "2026-01-01") & (lo.index < ASOF)].min()))
st = px["^STI"].dropna()
st3 = st[st.index >= START]
out["sti"] = dict(close=r2(st.iloc[-1]), from_high=r2((st.iloc[-1] / st3.max() - 1) * 100), high=r2(st3.max()), high_date=str(st3.idxmax().date()),
                  last_lower=str(st3[st3 <= st.iloc[-1]].index[-2].date()) if (st3 <= st.iloc[-1]).sum() > 1 else None)

# ---------- 5. FX: yen at 162 before BOJ, Asian currencies weak despite equity rally
fx = {}
for tk in ["JPY=X", "KRW=X", "TWD=X", "IDR=X", "INR=X", "CNY=X", "AUDUSD=X"]:
    s = px[tk].dropna()
    s3 = s[s.index >= START]
    fx[tk] = dict(now=round(float(s.iloc[-1]), 4), last4=[[str(i.date()), round(float(v), 4)] for i, v in s.iloc[-4:].items()],
                  d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                  max_since_start=round(float(s3.max()), 4), max_date=str(s3.idxmax().date()),
                  pct_rank_3y=r2((s3 < s.iloc[-1]).mean() * 100))
out["fx"] = fx
j = px["JPY=X"].dropna()
j3 = j[j.index >= START]
out["usdjpy"] = dict(now=r2(j.iloc[-1]), max_3y=r2(j3.max()), max_date=str(j3.idxmax().date()),
                     last_higher=str(j3[j3 >= j.iloc[-1]].index[-2].date()) if (j3 >= j.iloc[-1]).sum() > 1 else None)

# ---------- 6. Rate-sensitive ETFs the day before the BOJ decision
rs = {}
for tk in ["2510.T", "1343.T", "1489.T", "2516.T"]:
    s = px[tk].dropna()
    r = s.pct_change() * 100
    r = r[r.index >= START]
    hh = r.iloc[:-1]
    rs[tk] = dict(name=idx[tk], d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / hh.iloc[-250:].std()), n_ge_today=int((hh >= r.iloc[-1]).sum()), n=int(len(hh)),
                  prev_d1=r2(r.iloc[-2]), d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                  last4=[[str(i.date()), r2(v)] for i, v in s.iloc[-4:].items()])
out["rate_sensitive"] = rs

# ---------- 7. CME futures vs cash close; NQ
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]), gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100),
                  open=r2(op["^N225"].loc[ASOF]), cme_prev_row=r2(nkd.iloc[-2]),
                  nq_now=r2(px["NQ=F"].dropna().iloc[-1]), nq_prev=r2(px["NQ=F"].dropna().iloc[-2]),
                  nq_chg=r2((px["NQ=F"].dropna().iloc[-1] / px["NQ=F"].dropna().iloc[-2] - 1) * 100))

# ---------- 8. Margin (12/16 application) and investor flows
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())[-8:]
mh = []
for i in range(1, len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    mh.append([str(pd.Timestamp(dates[i]).date()), int((x > y).sum()), int((x < y).sum()), r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
mg = {}
for code, n_ in [("285A", "キオクシア"), ("6857", "アドバンテスト"), ("8035", "東京エレクトロン"), ("9984", "ソフトバンクG"), ("8306", "三菱UFJ"),
                 ("8316", "三井住友FG"), ("8411", "みずほFG"), ("5803", "フジクラ"), ("7974", "任天堂"), ("7011", "三菱重工")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    if len(xx) < 6:
        continue
    mg[code] = dict(name=n_, last_date=str(xx.index[-1].date()), chg_1d=r2((xx.iloc[-1] / xx.iloc[-2] - 1) * 100),
                    chg_5d=r2((xx.iloc[-1] / xx.iloc[-6] - 1) * 100))
out["margin_stock"] = mg
mr = json.load(open(D + "margin_report.json"))
prev_top = {"285A": 8752.0, "9984": 3766.0, "8306": None, "6857": 25780.0, "8035": 8116.0}
out["margin_top_today"] = [[x["name"], x["close"], x["est_cost"], x["est_pnl_pct"], r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
iw = pd.read_parquet(D + "investor_weekly.parquet")
iw["foreign_net_oku"] = (iw.foreign_buy - iw.foreign_sell) / 1e8
iw["ind_margin_net_oku"] = (iw.ind_margin_buy - iw.ind_margin_sell) / 1e8
out["investor_weekly_last6"] = [[str(r.week_end)[:10], r2(r.foreign_net_oku), r2(r.ind_margin_net_oku)] for _, r in iw.tail(6).iterrows()]
fn = iw.foreign_net_oku
out["foreign_streak"] = dict(n_sell_weeks_in_last=int((fn.tail(6) < 0).sum()), sum_last6=r2(fn.tail(6).sum()))

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
