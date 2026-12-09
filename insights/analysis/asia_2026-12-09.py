"""Japan & Asia edition 2026-12-09: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; manually triggered run after the Tokyo close).
daily-review/data/prices_jp.parquet does NOT include 2026-12-09 at the time of writing, so constituent-level
breadth / sector ETFs are not computed for today; reported values (TOPIX, prime breadth, contributions) are cited
in the edition JSON instead.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-09")
PREV = pd.Timestamp("2026-12-08")
START = "2023-09-01"
out = {}
daily = pd.read_parquet(D + "daily.parquet")
daily["date"] = pd.to_datetime(daily["date"])
px = daily.pivot_table(index="date", columns="ticker", values="close")
op = daily.pivot_table(index="date", columns="ticker", values="open")
hi = daily.pivot_table(index="date", columns="ticker", values="high")
lo = daily.pivot_table(index="date", columns="ticker", values="low")
vol = daily.pivot_table(index="date", columns="ticker", values="volume")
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


# ---------- 0. snapshot with sigma
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "000300.SS": "CSI300", "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^SET.BK": "タイSET",
       "^AXJO": "ASX200", "^NSEI": "Nifty50", "^BSESN": "SENSEX", "2330.TW": "TSMC", "005930.KS": "サムスン電子",
       "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト", "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG",
       "285A.T": "キオクシア", "4062.T": "イビデン", "3350.T": "メタプラネット", "2516.T": "グロース250ETF",
       "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF", "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)",
       "1357.T": "日経ダブルインバース", "1570.T": "日経レバレッジ", "2558.T": "S&P500ETF(東証)",
       "JPY=X": "ドル円", "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア",
       "CNY=X": "ドル人民元", "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物",
       "BTC-USD": "ビットコイン", "GC=F": "金先物", "HG=F": "銅先物", "CL=F": "WTI", "SI=F": "銀先物",
       "NVDA": "エヌビディア", "^SOX": "SOX指数", "MU": "マイクロン", "TSM": "TSMC ADR", "^TNX": "米10年金利"}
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
                   close_pos_in_range=r2((s.iloc[-1] - ll) / (hh - ll) * 100) if hh > ll else None,
                   d5=r2((s.iloc[-1] / s.iloc[-6] - 1) * 100), d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                   from_3y_high=r2((s.iloc[-1] / s[s.index >= START].max() - 1) * 100))
out["snapshot"] = snap

# ---------- 1. Index-led: Nikkei -1.10% vs TOPIX -0.57% (reported). NT ratio; 1321 vs 1306 intraday
topix = {"2026-12-08": 3893.24, "2026-12-09": 3870.89}  # reported (Kyodo / FISCO)
n225 = px["^N225"]
out["nt_ratio"] = dict(today=round(float(n225.loc[ASOF]) / topix["2026-12-09"], 3),
                       prev=round(float(n225.loc[PREV]) / topix["2026-12-08"], 3),
                       topix_d1=r2((topix["2026-12-09"] / topix["2026-12-08"] - 1) * 100))
# Reported: TEL + Advantest pushed the index down ~631-632 yen. Nikkei excl. those two:
rep_two = 632.0
chg = float(n225.loc[ASOF] - n225.loc[PREV])
out["two_stock"] = dict(n225_chg_yen=r2(chg), two_stock_yen=-rep_two, rest_yen=r2(chg + rep_two),
                        rest_pct=r2((chg + rep_two) / float(n225.loc[PREV]) * 100), two_share_pct=r2(rep_two / -chg * 100))
# history: how often Nikkei fell >=1% while TOPIX fell less than 0.6%? use EWJ? no TOPIX series -> use 1306 from prices_jp up to PREV
if "1306.T" in jpc and "1321.T" in jpc:
    a = jpc["1321.T"].pct_change() * 100
    b = jpc["1306.T"].pct_change() * 100
    sp = (a - b).dropna()
    sp = sp[sp.index >= START]
    today_sp = (chg / float(n225.loc[PREV]) * 100) - out["nt_ratio"]["topix_d1"]
    out["nt_spread_hist"] = dict(today=r2(today_sp), n_le_3y=int((sp <= today_sp).sum()), n_days=int(len(sp)),
                                 sd=r2(sp.iloc[-250:].std()), sigma=r2(today_sp / sp.iloc[-250:].std()))

# 60m bars (JST)
bars = {}
for t in ["1321.T", "1306.T", "2516.T", "1570.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    if b.empty:
        continue
    loc = b.index.tz_convert("Asia/Tokyo")
    days = sorted(set(loc.normalize().tz_localize(None)))
    if ASOF not in days:
        continue
    pdays = [d for d in days if d < ASOF]
    pc = float(b[loc.normalize().tz_localize(None) == pdays[-1]].close.iloc[-1])
    bd = b[loc.normalize().tz_localize(None) == ASOF]
    bars[t] = dict(prev_close_60m=pc, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pc - 1) * 100),
                                             r2((r.high / pc - 1) * 100), r2((r.close / pc - 1) * 100), int(r.volume)]
                                            for i, r in bd.iterrows()],
                   vol_today=int(bd.volume.sum()))
    # volume vs past 20 sessions
    vols = [int(b[loc.normalize().tz_localize(None) == d].volume.sum()) for d in pdays[-20:]]
    bars[t]["vol_vs_20d_median"] = r2(bars[t]["vol_today"] / np.median(vols)) if vols else None
out["bars"] = bars
# 1321 - 1306 path difference per bar
if "1321.T" in bars and "1306.T" in bars:
    out["bars_nt_gap"] = [[x[0], r2(x[3] - y[3])] for x, y in zip(bars["1321.T"]["path"], bars["1306.T"]["path"])]

# ---------- 2. Futures lead: CME close vs cash; open gap
nk_open = float(op["^N225"].loc[ASOF])
out["open_gap"] = dict(open_pct=snap["^N225"]["open_pct"], low_pct=snap["^N225"]["low_pct"], high_pct=snap["^N225"]["high_pct"],
                       close_pct=snap["^N225"]["d1"], close_pos=snap["^N225"]["close_pos_in_range"],
                       open_to_close_pct=r2((float(n225.loc[ASOF]) / nk_open - 1) * 100),
                       chicago_vs_osaka_reported=-310)
# history: days where open gap <= -0.5% ; share closing below open
s, r = rets("^N225")
og = ((op["^N225"] / px["^N225"].shift(1) - 1) * 100).dropna()
oc = ((px["^N225"] / op["^N225"] - 1) * 100).dropna()
dfo = pd.DataFrame(dict(og=og, oc=oc)).dropna()
dfo = dfo[dfo.index >= START]
g = dfo[(dfo.og <= -0.5) & (dfo.index < ASOF)]
out["gap_down_days"] = dict(n=int(len(g)), share_close_below_open=r2((g.oc < 0).mean() * 100), median_oc=r2(g.oc.median()))

# ---------- 3. TEL -8%: rarity, alternating pattern; AI names in Japan and Asia
ai = {}
for t in ["8035.T", "6857.T", "9984.T", "285A.T", "4062.T", "000660.KS", "005930.KS", "2330.TW", "NVDA", "MU", "^SOX", "TSM"]:
    if t not in px:
        continue
    s2, r2_ = rets(t)
    last = r2_.iloc[-6:]
    ai[t] = dict(name=idx.get(t, t), last_date=str(r2_.index[-1].date()), d1=r2(r2_.iloc[-1]),
                 sigma=snap.get(t, {}).get("sigma"), n_as_big_3y=snap.get(t, {}).get("n_as_big_3y"),
                 last6=[[str(d.date()), r2(v)] for d, v in last.items()],
                 sign_flips_last6=int((np.sign(last).diff().abs() > 0).sum()),
                 abs_mean_last5=r2(last.iloc[-5:].abs().mean()), abs_mean_250=r2(r2_.iloc[-251:-1].abs().mean()),
                 d21=snap.get(t, {}).get("d21"), from_3y_high=snap.get(t, {}).get("from_3y_high"))
out["ai_names"] = ai
# TEL: past days with <= -7.5%: next-day returns
s2, rt = rets("8035.T")
bigd = rt[(rt <= -7.5)].index
cases = []
for d in bigd:
    i = s2.index.get_loc(d)
    if d == ASOF:
        continue
    cases.append(dict(date=str(d.date()), d1=r2(rt.loc[d]),
                      next1=r2((s2.iloc[i + 1] / s2.iloc[i] - 1) * 100) if i + 1 < len(s2) else None,
                      next5=r2((s2.iloc[i + 5] / s2.iloc[i] - 1) * 100) if i + 5 < len(s2) else None))
out["tel_big_drop_cases"] = cases
# TEL: count of days in last 10 sessions with |move| >= 5%, vs history distribution of such counts
ab = (rt.abs() >= 5).astype(int)
roll = ab.rolling(10).sum()
out["tel_big_move_cluster"] = dict(last10=int(roll.iloc[-1]), max_3y=int(roll.max()),
                                   n_days_ge_today=int((roll.iloc[:-1] >= roll.iloc[-1]).sum()),
                                   last10_moves=[[str(d.date()), r2(v)] for d, v in rt.iloc[-10:].items()])

# ---------- 4. Asia: chip-heavy markets vs others; FX
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "000300.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^SET.BK", "^AXJO"]
R = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in asia})
R = R[R.index >= START]
out["asia_today"] = {c: dict(d1=snap[c]["d1"], sigma=snap[c]["sigma"], date=snap[c]["date"]) for c in asia if c in snap}
out["asia_prev"] = R.loc[PREV].round(2).to_dict() if PREV in R.index else None
# Korea+Taiwan+Japan all down >=1%? and China flat - count days
kt = R[["^N225", "^KS11", "^TWII"]]
cn = R[["^HSI", "000001.SS"]]
cond = (kt.le(-0.9).sum(axis=1) >= 2) & (cn.abs().max(axis=1) <= 0.6)
out["north_asia_tech_down_china_flat"] = dict(today=bool(cond.loc[ASOF]) if ASOF in cond.index else None,
                                               n_3y=int(cond.iloc[:-1].sum()),
                                               dates_recent=[str(d.date()) for d in cond[cond].index[-8:]])
fx = {}
for t in ["JPY=X", "KRW=X", "TWD=X", "INR=X", "IDR=X", "CNY=X"]:
    if t in snap:
        fx[t] = dict(close=snap[t]["close"], d1=snap[t]["d1"], sigma=snap[t]["sigma"], d21=snap[t]["d21"],
                     from_3y_high=snap[t]["from_3y_high"], date=snap[t]["date"])
out["fx"] = fx
# USDJPY level rank: days above today's level in 3y
s_jpy = px["JPY=X"].dropna()
s_jpy3 = s_jpy[s_jpy.index >= START]
out["usdjpy_level"] = dict(today=r2(s_jpy.iloc[-1]), n_days_higher_3y=int((s_jpy3.iloc[:-1] > s_jpy.iloc[-1]).sum()),
                           max_3y=r2(s_jpy3.max()), max_date=str(s_jpy3.idxmax().date()))

# ---------- 5. Defensive vs growth inside Japan (ETFs available in daily)
dg = {t: snap[t] for t in ["2516.T", "1489.T", "1343.T", "2510.T", "1545.T", "2558.T", "3350.T"] if t in snap}
out["jp_style_etfs"] = dg
s3, r3 = rets("2516.T")
# streak of declines
st = 0
for v in r3.iloc[::-1]:
    if v < 0:
        st += 1
    else:
        break
out["growth_streak"] = dict(down_days=st, d4=r2((s3.iloc[-1] / s3.iloc[-5] - 1) * 100), from_3y_high=snap["2516.T"]["from_3y_high"],
                            d21=snap["2516.T"]["d21"])

# ---------- 6. Same move as yesterday? Asia cross-market correlation of today vs yesterday's moves
y = R.loc[PREV].dropna(); tdy = R.loc[ASOF].dropna()
both = pd.concat([y.rename("prev"), tdy.rename("today")], axis=1).dropna()
out["asia_today_vs_prev_corr"] = r2(both.prev.corr(both.today))
out["asia_today_vs_prev"] = both.round(2).to_dict(orient="index")
# Nikkei alternating: last 6 days
out["n225_last6"] = [[str(d.date()), r2(v)] for d, v in rets("^N225")[1].iloc[-6:].items()]

# ---------- 7. margin: latest stock-level changes
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("9984", "ソフトバンクG"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("8035", "東京エレクトロン"),
                 ("5803", "フジクラ"), ("8411", "みずほFG"), ("7974", "任天堂"), ("6920", "レーザーテック")]:
    x = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (x.pct_change() * 100).dropna()
    if len(ch) < 5:
        continue
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(ch.iloc[-1]), prev_chg=r2(ch.iloc[-2]),
                    chg_since_first=r2((x.iloc[-1] / x.iloc[0] - 1) * 100), first=str(x.index[0].date()))
out["margin_1d"] = mg
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()),
                                n_up=int((a["buy_shs"] > b["buy_shs"].reindex(a.index)).sum()),
                                n_down=int((a["buy_shs"] < b["buy_shs"].reindex(a.index)).sum()))
# margin buy peak 6/26 -> 6-month (制度信用) maturity around late December
mw = json.load(open(D + "margin_report.json"))["total"]
ser = pd.Series({pd.Timestamp(d): v for d, v in mw["series_buy_oku"]})
jun = ser[(ser.index >= "2026-06-01") & (ser.index <= "2026-07-10")]
out["margin_june"] = dict(weeks=[[str(d.date()), v] for d, v in jun.items()],
                          latest=[str(ser.index[-1].date()), float(ser.iloc[-1])],
                          chg_from_peak_pct=r2((ser.iloc[-1] / ser.max() - 1) * 100))

# ---------- 8. US overnight context (latest US close in data)
out["us_prev"] = {t: snap[t] for t in ["NVDA", "^SOX", "MU", "TSM", "NQ=F", "ES=F", "^TNX"] if t in snap}

json.dump(out, open("insights/data/analysis/asia_2026-12-09.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))

# ---------- 9. add-ons: yen weaker on a Nikkei down day; TEL big-drop case stats; afternoon range
nr = px["^N225"].pct_change() * 100
jr = px["JPY=X"].pct_change() * 100
kr = px["KRW=X"].pct_change() * 100
dfj = pd.DataFrame(dict(n=nr, j=jr, k=kr)).dropna()
dfj = dfj[dfj.index >= START]
c = (dfj.n <= -1.0) & (dfj.j >= 0.5)
dn = dfj[dfj.n <= -1.0]
out["nikkei_down_yen_weak"] = dict(n_3y=int(c.iloc[:-1].sum()), n_nikkei_down1=int(len(dn) - 1),
                                   share_yen_weaker_on_down1=r2((dn.j.iloc[:-1] > 0).mean() * 100),
                                   median_jpy_on_down1=r2(dn.j.iloc[:-1].median()),
                                   dates=[str(d.date()) for d in c[c].index[-6:]])
cs = [x for x in out["tel_big_drop_cases"]]
n1 = [x["next1"] for x in cs if x["next1"] is not None]
n5 = [x["next5"] for x in cs if x["next5"] is not None]
out["tel_big_drop_stats"] = dict(n=len(cs), next1_median=r2(np.median(n1)), next1_up=int(sum(v > 0 for v in n1)),
                                 next5_median=r2(np.median(n5)), next5_up=int(sum(v > 0 for v in n5)))
p = out["bars"]["1321.T"]["path"]
am = [x for x in p if x[0] < "12:00"]
pm = [x for x in p if x[0] >= "12:00"]
out["am_pm_range_1321"] = dict(am_low=min(x[1] for x in am), am_high=max(x[2] for x in am),
                               pm_low=min(x[1] for x in pm), pm_high=max(x[2] for x in pm))
json.dump(out, open("insights/data/analysis/asia_2026-12-09.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: out[k] for k in ["nikkei_down_yen_weak", "tel_big_drop_stats", "am_pm_range_1321"]}, ensure_ascii=False))

# ---------- 10. volume excluding the 09:00 bar (it shows 0 volume on several days, a data gap)
vx = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].copy()
    loc = b.date.dt.tz_convert("Asia/Tokyo")
    b["d"] = loc.dt.normalize()
    b["h"] = loc.dt.hour
    x = b[b.h >= 10].groupby("d").volume.sum()
    vx[t] = dict(today=int(x.iloc[-1]), ratio_vs_20d_median=r2(x.iloc[-1] / x.iloc[-21:-1].median()))
out["volume_ex9"] = vx
json.dump(out, open("insights/data/analysis/asia_2026-12-09.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(vx))
