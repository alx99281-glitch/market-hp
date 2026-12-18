"""Japan & Asia edition 2026-12-18: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-18 10:18 UTC, manually triggered, after the Asian closes
except India) and daily-review/data/prices_jp.parquet (last date 12/17, so 12/18 constituent breadth / sectors are NOT computed here
and are cited from reports in the edition JSON).
BOJ hike decision dates (Tokyo) are from reports: 2024-03-19, 2024-07-31, 2025-01-24, 2025-12-19, 2026-06-16, 2026-09-18, 2026-12-18.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-18")
PREV = pd.Timestamp("2026-12-17")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-18.json"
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
       "1570.T": "日経レバETF", "1357.T": "日経ダブルインバースETF", "3350.T": "メタプラネット",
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
us = {}
for t in ["^SOX", "NVDA", "MU", "^GSPC", "^NDX", "SMH"]:
    s = px[t].dropna()
    r = s.pct_change() * 100
    us[t] = dict(date=str(s.index[-1].date()), close=r2(s.iloc[-1]), d1=r2(r.iloc[-1]), d2=r2((s.iloc[-1] / s.iloc[-3] - 1) * 100),
                 sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()))
mu = px["MU"].dropna()
mu3 = mu[mu.index >= "2026-01-01"]
us["MU"].update(max_2026=r2(mu3.max()), max_date=str(mu3.idxmax().date()), from_max=r2((mu.iloc[-1] / mu3.max() - 1) * 100))
out["us_overnight"] = us

# ---------- 1. SOX +8.65% (2-day +15%) -> Asian response vs history
sox = px["^SOX"].dropna()
soxr = (sox.pct_change() * 100)
sox2 = (sox / sox.shift(2) - 1) * 100
soxr = soxr[soxr.index >= START]
big_sox = soxr[soxr >= 4]
out["sox_today"] = dict(us_date=str(soxr.index[-1].date()), sox_d1=r2(soxr.iloc[-1]), sox_d2=r2(sox2.iloc[-1]),
                        n_ge4_hist=int((big_sox.index < soxr.index[-1]).sum()),
                        n_ge_today=int((soxr.iloc[:-1] >= soxr.iloc[-1]).sum()), n_hist=int(len(soxr) - 1),
                        n_d2_ge_today=int((sox2[(sox2.index >= START)].iloc[:-1] >= sox2.iloc[-1]).sum()))
asia_chip = {"^N225": "日経平均", "^TWII": "台湾加権", "^KS11": "KOSPI", "^HSI": "ハンセン", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン",
             "2330.TW": "TSMC", "000660.KS": "SKハイニックス", "005930.KS": "サムスン電子", "285A.T": "キオクシア"}
resp = {}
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
    tv = V[V.asia == ASOF]
    beta = hv.ret / hv.sox
    resp[tk] = dict(name=nm_, n=int(len(hv)), median=r2(hv.ret.median()), up=int((hv.ret > 0).sum()),
                    median_ratio_to_sox=r2(beta.median()), today=r2(tv.ret.iloc[0]) if len(tv) else None,
                    today_ratio=r2(tv.ret.iloc[0] / tv.sox.iloc[0]) if len(tv) else None,
                    n_le_today=int((hv.ret <= tv.ret.iloc[0]).sum()) if len(tv) else None,
                    n_ratio_le_today=int((beta <= tv.ret.iloc[0] / tv.sox.iloc[0]).sum()) if len(tv) else None)
out["sox_response"] = resp
# second consecutive SOX>=4% day (or 2-day >= 10%) -> Nikkei next day
pairs = []
for d in big_sox.index:
    if d >= ASOF - pd.Timedelta(days=2):
        continue
    if sox2.loc[d] >= 10:
        nn = px["^N225"].dropna()
        nxt = nn.index[nn.index > d]
        if len(nxt):
            pairs.append([str(d.date()), r2(soxr.loc[d]), r2(sox2.loc[d]), r2((nn.loc[nxt[0]] / nn[nn.index <= d].iloc[-1] - 1) * 100)])
out["sox_2d_ge10_next_n225"] = pairs

# ---------- 2. Micron after-hours -> memory vs equipment split in Asia
pairs = {"285A.T": "キオクシア", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "2330.TW": "TSMC"}
out["memory_vs_equip_today"] = {k: dict(name=v, d1=r2((px[k].dropna().iloc[-1] / px[k].dropna().iloc[-2] - 1) * 100),
                                        open=r2((op[k].loc[ASOF] / px[k].dropna().iloc[-2] - 1) * 100),
                                        high=r2((hi[k].loc[ASOF] / px[k].dropna().iloc[-2] - 1) * 100),
                                        low=r2((lo[k].loc[ASOF] / px[k].dropna().iloc[-2] - 1) * 100)) for k, v in pairs.items()}
# history: spread Kioxia - Advantest on days after big SOX up
k = px["285A.T"].pct_change() * 100
a = px["6857.T"].pct_change() * 100
spr = (k - a).dropna()
spr = spr[spr.index >= START]
out["kioxia_minus_advantest"] = dict(today=r2(spr.loc[ASOF]), n=int(len(spr) - 1), n_le_today=int((spr.iloc[:-1] <= spr.loc[ASOF]).sum()),
                                     first=str(spr.index[0].date()))
# memory (Kioxia, Samsung, Hynix avg) vs equipment (Advantest, TEL, TSMC avg) on SOX>=4 next days
memv, eqv = [], []
for d in big_sox.index:
    rows = {}
    for tk in pairs:
        s = px[tk].dropna()
        rr = s.pct_change() * 100
        nx = rr.index[rr.index > d]
        if len(nx) and (nx[0] - d).days <= 4:
            rows[tk] = (nx[0], float(rr.loc[nx[0]]))
    if all(t in rows for t in ["005930.KS", "000660.KS", "6857.T", "8035.T", "2330.TW"]):
        m = np.mean([rows[t][1] for t in ["005930.KS", "000660.KS"]])
        e = np.mean([rows[t][1] for t in ["6857.T", "8035.T", "2330.TW"]])
        memv.append((rows["6857.T"][0], m - e))
M = pd.DataFrame(memv, columns=["d", "spread"]).set_index("d")
out["korea_mem_minus_equip_after_sox4"] = dict(n=int((M.index < ASOF).sum()), median=r2(M[M.index < ASOF].spread.median()),
                                               today=r2(M.spread.get(ASOF)), n_le_today=int((M[M.index < ASOF].spread <= M.spread.get(ASOF)).sum()))

# ---------- 3. BOJ hike days: Nikkei, USDJPY, bond ETF, REIT, high-div
hikes = ["2024-03-19", "2024-07-31", "2025-01-24", "2025-12-19", "2026-06-16", "2026-09-18", "2026-12-18"]
rows = []
for d in hikes:
    d = pd.Timestamp(d)
    row = [str(d.date())]
    for tk in ["^N225", "JPY=X", "2510.T", "1343.T", "1489.T"]:
        s = px[tk].dropna()
        if d not in s.index:
            row.append(None)
            continue
        i = s.index.get_loc(d)
        row.append(r2((s.iloc[i] / s.iloc[i - 1] - 1) * 100))
    # next day nikkei
    s = px["^N225"].dropna()
    if d in s.index and s.index.get_loc(d) + 1 < len(s):
        i = s.index.get_loc(d)
        row.append(r2((s.iloc[i + 1] / s.iloc[i] - 1) * 100))
        row.append(r2((s.iloc[min(i + 5, len(s) - 1)] / s.iloc[i] - 1) * 100) if i + 5 < len(s) else None)
    else:
        row += [None, None]
    rows.append(row)
out["boj_hike_days"] = dict(cols=["date", "N225", "USDJPY", "国債ETF", "REIT ETF", "高配当50", "N225翌日", "N225 5日後"], rows=rows)
# Note: JPY=X daily row date = UTC date of quote; on Tokyo day the close is ~ Europe/US session.

# ---------- 4. Index-led? intraday 60m path of 1321/1306, NT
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
    close_last = path[-1][4]
    bars[tk] = dict(path=path, open=path[0][1], close_last=close_last, day_high=max(p[3] for p in path), day_low=min(p[2] for p in path),
                    giveback_from_high=r2(max(p[3] for p in path) - close_last))
    # history: days where open gap >= +0.8% and close below open-to-high midpoint (faded) -- share
    rows = []
    for d in dl.index[1:]:
        x = b[dd == d]
        if not len(x):
            continue
        pc = dl.shift(1).loc[d]
        rows.append((d, (x.open.iloc[0] / pc - 1) * 100, (x.high.max() / pc - 1) * 100, (x.close.iloc[-1] / pc - 1) * 100))
    Hh = pd.DataFrame(rows, columns=["d", "open", "high", "close"]).set_index("d")
    g = Hh[(Hh.open >= 0.8) & (Hh.index < ASOF)]
    g = g.assign(giveback=g.high - g.close)
    bars[tk]["hist_gap_up08"] = dict(n=int(len(g)), median_close=r2(g.close.median()), median_high=r2(g.high.median()),
                                     median_giveback=r2(g.giveback.median()),
                                     n_giveback_ge_today=int((g.giveback >= bars[tk]["giveback_from_high"]).sum()), first=str(Hh.index[0].date()))
out["bars"] = bars
NT = pd.DataFrame(dict(a=daily_last["1321.T"].pct_change() * 100, b=daily_last["1306.T"].pct_change() * 100)).dropna()
NT["d"] = NT.a - NT.b
td = NT.loc[ASOF]
hh = NT[NT.index < ASOF]
out["etf_gap"] = dict(etf1321=r2(td.a), etf1306=r2(td.b), gap=r2(td.d), n=int(len(hh)), n_ge_today=int((hh.d >= td.d).sum()), first=str(NT.index[0].date()))
topix = {"2026-12-17": 3815.97, "2026-12-18": 3844.38}  # reported
n = px["^N225"].dropna()
out["nt"] = dict(topix_d1=r2((topix["2026-12-18"] / topix["2026-12-17"] - 1) * 100),
                 nt_today=round(float(n.loc[ASOF]) / topix["2026-12-18"], 3), nt_prev=round(float(n.loc[PREV]) / topix["2026-12-17"], 3))
# NT ratio history using 1321/1306 ratio as proxy: percentile of today's ratio level over the history
ratio = (daily_last["1321.T"] / daily_last["1306.T"]).dropna()
out["nt_proxy_pct_rank"] = dict(pct=r2((ratio < ratio.loc[ASOF]).mean() * 100), n=int(len(ratio)), first=str(ratio.index[0].date()),
                                max_date=str(ratio.idxmax().date()))
contrib = {"アドバンテスト": 297, "アドバンテスト+ファーストリテ": 357}  # reported (Fisco), approx yen
chg = float(n.loc[ASOF] - n.loc[PREV])
out["contrib_share"] = dict(n225_chg=r2(chg), adv_share=r2(297 / chg * 100), two_share=r2(357 / chg * 100),
                            ex_two_pct=r2((chg - 357) / n.loc[PREV] * 100))
# Advantest close-to-close in yen and its price weight
out["advantest_move"] = dict(prev=r2(px["6857.T"].loc[PREV]), close=r2(px["6857.T"].loc[ASOF]), yen=r2(px["6857.T"].loc[ASOF] - px["6857.T"].loc[PREV]))
# CME
nkd = px["NKD=F"].dropna()
out["cme"] = dict(cme_now=r2(nkd.iloc[-1]), close=r2(n.loc[ASOF]), gap=r2(nkd.iloc[-1] - n.loc[ASOF]),
                  gap_pct=r2((nkd.iloc[-1] / n.loc[ASOF] - 1) * 100), open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]),
                  low=r2(lo["^N225"].loc[ASOF]), cme_prev_row=r2(nkd.iloc[-2]),
                  nq_now=r2(px["NQ=F"].dropna().iloc[-1]), es_now=r2(px["ES=F"].dropna().iloc[-1]))

# ---------- 5. Asia breadth: SOX big up day but KOSPI flat; Korea weak vs Japan/Taiwan; Jakarta, AUD
A = pd.DataFrame({k: px[k].pct_change() * 100 for k in ["^N225", "^TWII", "^KS11", "^HSI", "000001.SS", "^STI", "^JKSE", "^AXJO"]})
A = A[A.index >= START]
ks = A["^KS11"].dropna()
# KOSPI response distribution after SOX>=4 (from resp) -> already. Also KOSPI 5d / 21d vs N225, TWII
rel = {}
for t in ["^N225", "^TWII", "^KS11", "^HSI", "^STI", "^JKSE"]:
    s = px[t].dropna()
    rel[t] = dict(d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                  from_52w_high=r2((s.iloc[-1] / s.iloc[-250:].max() - 1) * 100), high_date=str(s.iloc[-250:].idxmax().date()))
out["asia_rel"] = rel
fx = {}
for tk in ["JPY=X", "KRW=X", "TWD=X", "IDR=X", "INR=X", "CNY=X", "AUDUSD=X"]:
    s = px[tk].dropna()
    r = s.pct_change() * 100
    fx[tk] = dict(now=round(float(s.iloc[-1]), 4), d1=r2(r.iloc[-1]), sigma=r2(r.iloc[-1] / r.iloc[-251:-1].std()),
                  d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                  last3=[[str(i.date()), round(float(v), 4)] for i, v in s.iloc[-3:].items()])
out["fx"] = fx
j = px["JPY=X"].dropna()
jr = j.pct_change() * 100
out["usdjpy_hist"] = dict(n_yen_up_ge_today=int((jr.iloc[-751:-1] <= jr.iloc[-1]).sum()), n=750)

# ---------- 6. Margin (12/17 application = the +2.99% day): did longs exit into the rally?
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
dates = sorted(ms.date.unique())
mh = []
nr = n.pct_change() * 100
for i in range(max(1, len(dates) - 10), len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    tot_x = float(ms[ms.date == dates[i]]["buy_shs"].sum())
    tot_y = float(ms[ms.date == dates[i - 1]]["buy_shs"].sum())
    mh.append([str(pd.Timestamp(dates[i]).date()), int((x > y).sum()), int((x < y).sum()), r2((tot_x / tot_y - 1) * 100), r2(nr.get(pd.Timestamp(dates[i])))])
out["margin_breadth_hist"] = mh
# across all dates in history: relationship between nikkei day return and share of names with falling buy balance
allrows = []
for i in range(1, len(dates)):
    x = ms[ms.date == dates[i]].set_index("code")["buy_shs"]
    y = ms[ms.date == dates[i - 1]].set_index("code")["buy_shs"].reindex(x.index)
    allrows.append((pd.Timestamp(dates[i]), float((x < y).mean() * 100), nr.get(pd.Timestamp(dates[i]))))
AR = pd.DataFrame(allrows, columns=["d", "dec_share", "n225"]).dropna()
out["margin_dec_share_vs_n225"] = dict(n=int(len(AR)), corr=r2(AR.dec_share.corr(AR.n225)),
                                       today=r2(AR.set_index("d").dec_share.get(PREV)),
                                       max=r2(AR.dec_share.max()), rank_today=int((AR.dec_share >= AR.set_index("d").dec_share.get(PREV)).sum()))
mr = json.load(open(D + "margin_report.json"))
out["margin_top"] = [[x["name"], x["buy_chg_1d_pct"], x["buy_chg_5d_pct"], x["close"], x["est_cost"], x["est_pnl_pct"],
                      r2((x["est_cost"] / x["close"] - 1) * 100)] for x in mr["top"]]
out["margin_top_agg"] = mr["top_agg"]
# stock 1d return on 12/17 for top names
out["top_ret_1217"] = {c: r2((px[c].loc[PREV] / px[c].dropna()[px[c].dropna().index < PREV].iloc[-1] - 1) * 100) for c in ["285A.T", "9984.T", "6857.T", "8035.T", "7974.T", "8411.T"] if c in px}

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot", "bars")}, ensure_ascii=False, default=str))
print(json.dumps(out["snapshot"], ensure_ascii=False))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "path"} | {"path": v["path"]} for k, v in out["bars"].items()}, ensure_ascii=False))
