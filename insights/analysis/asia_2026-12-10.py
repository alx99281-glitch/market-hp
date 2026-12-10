"""Japan & Asia edition 2026-12-10: verification analyses.
Data: /tmp/market-data (GitHub Actions, Yahoo Finance / JPX; commit 2026-12-10 09:57 UTC, after the Tokyo close)
and daily-review/data/prices_jp.parquet (Nikkei 225 constituents + sector ETFs, includes 2026-12-10).
Reported values (TOPIX close, prime breadth, contributions, turnover) are cited in the edition JSON, not computed.
"""
import json
import numpy as np
import pandas as pd

D = "/tmp/market-data/"
ASOF = pd.Timestamp("2026-12-10")
PREV = pd.Timestamp("2026-12-09")
PREV2 = pd.Timestamp("2026-12-08")
START = "2023-09-01"
OUT = "insights/data/analysis/asia_2026-12-10.json"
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
_nm = json.load(open(D + "jp_names.json"))
names = {k[:4]: v["name"] for k, v in _nm.items()}
out["prices_jp_last_date"] = str(jpc.index.max().date())


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def rets(t, frame=px):
    s = frame[t].dropna()
    r = (s.pct_change() * 100).dropna()
    return s, r[r.index >= START]


# ---------- 0. snapshot with sigma
idx = {"^N225": "日経平均", "^KS11": "KOSPI", "^TWII": "台湾加権", "^HSI": "ハンセン", "000001.SS": "上海総合",
       "^STI": "STI", "^JKSE": "インドネシア総合", "^KLSE": "KLCI", "^AXJO": "ASX200", "^NSEI": "Nifty50", "^BSESN": "SENSEX",
       "2330.TW": "TSMC", "005930.KS": "サムスン電子", "000660.KS": "SKハイニックス", "6857.T": "アドバンテスト",
       "8035.T": "東京エレクトロン", "9984.T": "ソフトバンクG", "285A.T": "キオクシア", "4062.T": "イビデン",
       "3350.T": "メタプラネット", "2516.T": "グロース250ETF", "1343.T": "東証REIT ETF", "1489.T": "高配当50ETF",
       "2510.T": "国債ETF", "1545.T": "NASDAQ100ETF(東証)", "1570.T": "日経レバレッジ", "JPY=X": "ドル円",
       "KRW=X": "ドルウォン", "TWD=X": "ドル台湾ドル", "INR=X": "ドルルピー", "IDR=X": "ドルルピア", "CNY=X": "ドル人民元",
       "NKD=F": "CME日経先物", "NQ=F": "ナスダック100先物", "ES=F": "S&P500先物", "BTC-USD": "ビットコイン",
       "GC=F": "金先物", "NVDA": "エヌビディア", "^SOX": "SOX指数", "MU": "マイクロン", "AVGO": "ブロードコム",
       "TSM": "TSMC ADR", "^TNX": "米10年金利", "^VIX": "VIX", "MSTR": "ストラテジー", "INDA": "INDA", "EWY": "EWY"}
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

# ---------- 1. Intraday round trip: high +1.8% -> below prior close -> +0.77%
n225 = px["^N225"]
pc = float(n225.loc[PREV])
out["n225_day"] = dict(prev_close=r2(pc), open=r2(op["^N225"].loc[ASOF]), high=r2(hi["^N225"].loc[ASOF]),
                       low=r2(lo["^N225"].loc[ASOF]), close=r2(n225.loc[ASOF]),
                       open_pct=snap["^N225"]["open_pct"], high_pct=snap["^N225"]["high_pct"], low_pct=snap["^N225"]["low_pct"],
                       range_yen=r2(hi["^N225"].loc[ASOF] - lo["^N225"].loc[ASOF]),
                       range_pct_of_prev=r2((hi["^N225"].loc[ASOF] - lo["^N225"].loc[ASOF]) / pc * 100),
                       close_pos_in_range=snap["^N225"]["close_pos_in_range"])
# History: days where high >= +1.5% and low <= 0 (traded both sides), how they closed / next day
hp = (hi["^N225"] / n225.shift(1) - 1) * 100
lp = (lo["^N225"] / n225.shift(1) - 1) * 100
cp = n225.pct_change() * 100
rng = (hi["^N225"] - lo["^N225"]) / n225.shift(1) * 100
H = pd.DataFrame(dict(h=hp, l=lp, c=cp, rng=rng, nxt=cp.shift(-1))).dropna(subset=["h", "l", "c"])
H = H[H.index >= START]
cond = (H.h >= 1.5) & (H.l <= 0)
cases = H[cond & (H.index < ASOF)]
out["round_trip_days"] = dict(n_3y=int(len(cases)), share_close_up=r2((cases.c > 0).mean() * 100),
                              median_close=r2(cases.c.median()), next_day_median=r2(cases.nxt.median()),
                              next_day_up=int((cases.nxt > 0).sum()), next_n=int(cases.nxt.notna().sum()),
                              recent=[[str(d.date()), r2(x.h), r2(x.l), r2(x.c)] for d, x in cases.tail(6).iterrows()])
out["range_rank"] = dict(today=r2(H.rng.loc[ASOF]), pctile_3y=r2((H.rng.iloc[:-1] < H.rng.loc[ASOF]).mean() * 100),
                         median_250=r2(H.rng.iloc[-251:-1].median()))

# 60m bars (JST), 1321 / 1306 vs NQ=F daily context
bars = {}
for t in ["1321.T", "1306.T"]:
    b = intr[intr.ticker == t].set_index("date").sort_index()
    loc = b.index.tz_convert("Asia/Tokyo")
    dd = loc.normalize().tz_localize(None)
    days = sorted(set(dd))
    pdays = [x for x in days if x < ASOF]
    pcl = float(jpc[t].loc[PREV]) if t in jpc and PREV in jpc.index else float(b[dd == pdays[-1]].close.iloc[-1])
    bd = b[dd == ASOF]
    bars[t] = dict(prev_close=pcl, path=[[i.tz_convert("Asia/Tokyo").strftime("%H:%M"), r2((r.low / pcl - 1) * 100),
                                         r2((r.high / pcl - 1) * 100), r2((r.close / pcl - 1) * 100), int(r.volume)]
                                        for i, r in bd.iterrows()],
                   close_daily_pct=r2((jpc[t].loc[ASOF] / pcl - 1) * 100) if t in jpc else None)
    x = b[loc.hour >= 10].groupby(dd[loc.hour >= 10]).volume.sum()
    bars[t]["vol_ex9_vs_20d_median"] = r2(x.iloc[-1] / x.iloc[-21:-1].median())
out["bars"] = bars
out["bars_nt_gap"] = [[x[0], r2(x[3] - y[3])] for x, y in zip(bars["1321.T"]["path"], bars["1306.T"]["path"])]

# ---------- 2. Breadth: Nikkei 225 constituents today vs the two prior days
etf_like = [c for c in jpc.columns if c[:2] in ("13", "16", "15", "25") and len(c) == 6 and c[:4].isdigit() and int(c[:4]) < 2600 and int(c[:4]) >= 1300]
cons = [c for c in jpc.columns if c not in etf_like and c != "^N225"]
R = jpc[cons].pct_change() * 100
br = {}
for d in [PREV2, PREV, ASOF]:
    x = R.loc[d].dropna()
    br[str(d.date())] = dict(n=int(len(x)), up=int((x > 0).sum()), down=int((x < 0).sum()), eqw_mean=r2(x.mean()),
                             median=r2(x.median()))
out["breadth_225"] = br
x = R.loc[ASOF].dropna()
out["top_movers_225"] = dict(up=[[c, names.get(c.replace(".T", ""), c), r2(v)] for c, v in x.sort_values().tail(10)[::-1].items()],
                             down=[[c, names.get(c.replace(".T", ""), c), r2(v)] for c, v in x.sort_values().head(10).items()])
# history of up-share among constituents
up_share = (R[R.index >= START].gt(0).sum(axis=1) / R[R.index >= START].notna().sum(axis=1) * 100).dropna()
out["up_share_rank"] = dict(today=r2(up_share.loc[ASOF]), n_days_higher_3y=int((up_share.iloc[:-1] >= up_share.loc[ASOF]).sum()),
                            n_days=int(len(up_share) - 1))
# Nikkei vs eq-weight and TOPIX (reported)
topix = {"2026-12-09": 3870.89, "2026-12-10": 3894.61}  # reported (Kyodo via Chunichi / FISCO)
out["nt"] = dict(today=round(float(n225.loc[ASOF]) / topix["2026-12-10"], 3), prev=round(pc / topix["2026-12-09"], 3),
                 topix_d1=r2((topix["2026-12-10"] / topix["2026-12-09"] - 1) * 100))
# reported contribution SBG 127.83 + Fast Retailing 83.33 = ~211 (FISCO)
chg = float(n225.loc[ASOF] - pc)
out["contrib"] = dict(n225_chg=r2(chg), top2_reported=211.16, rest=r2(chg - 211.16), rest_share_pct=r2((chg - 211.16) / chg * 100))

# ---------- 3. Sectors (TOPIX-17 ETFs 1617-1633 present in prices_jp)
sec_names = {"1617.T": "食品", "1618.T": "エネルギー資源", "1619.T": "建設・資材", "1620.T": "素材・化学", "1621.T": "医薬品",
             "1622.T": "自動車・輸送機", "1623.T": "鉄鋼・非鉄", "1624.T": "機械", "1625.T": "電機・精密", "1626.T": "情報通信・サービス他",
             "1627.T": "電力・ガス", "1628.T": "運輸・物流", "1629.T": "商社・卸売", "1630.T": "小売", "1631.T": "銀行",
             "1632.T": "金融(除く銀行)", "1633.T": "不動産"}
sec = {}
for t, nm in sec_names.items():
    if t in jpc:
        s = jpc[t].dropna()
        if ASOF in s.index and len(s) > 3:
            sec[t] = dict(name=nm, d1=r2((s.loc[ASOF] / s.loc[PREV] - 1) * 100),
                          prev=r2((s.loc[PREV] / s.loc[PREV2] - 1) * 100), vol=float(jp[(jp.ticker == t) & (jp.date == ASOF)].volume.iloc[0]))
out["sector_etfs"] = sec

# ---------- 4. TEL vs SOX: two days of large negative residual
s_tel, r_tel = rets("8035.T")
s_sox, r_sox = rets("^SOX")
# align: Tokyo day t vs SOX close of previous US day (latest US date < Tokyo date)
sox_prev = r_sox.reindex(r_tel.index, method=None)
us_dates = r_sox.index
mp = {}
for d in r_tel.index:
    u = us_dates[us_dates < d]
    if len(u):
        mp[d] = float(r_sox.loc[u[-1]])
A = pd.DataFrame(dict(tel=r_tel, sox=pd.Series(mp))).dropna()
fit = A.iloc[-251:-1]
beta = float(np.cov(fit.tel, fit.sox)[0, 1] / fit.sox.var())
alpha = float(fit.tel.mean() - beta * fit.sox.mean())
A["resid"] = A.tel - (alpha + beta * A.sox)
rsd = float(fit.tel.sub(alpha + beta * fit.sox).std())
two = A.resid.rolling(2).sum()
out["tel_vs_sox"] = dict(beta_250=r2(beta), corr_250=r2(fit.tel.corr(fit.sox)), resid_sd=r2(rsd),
                         last3=[[str(d.date()), r2(x.tel), r2(x.sox), r2(x.resid)] for d, x in A.tail(3).iterrows()],
                         two_day_resid=r2(two.iloc[-1]), two_day_resid_sigma=r2(two.iloc[-1] / (rsd * np.sqrt(2))),
                         n_two_day_le_3y=int((two.iloc[:-1] <= two.iloc[-1]).sum()), n_days=int(two.notna().sum() - 1))
# peers on the SOX +3.29% night
peer = ["8035.T", "6857.T", "285A.T", "4062.T", "000660.KS", "005930.KS", "2330.TW", "6920.T", "6146.T", "7735.T", "6723.T", "3436.T", "6526.T"]
pr = {}
for t in peer:
    fr = px if t in px else jpc
    if t not in fr:
        continue
    s, r = rets(t, fr)
    if ASOF in r.index:
        pr[t] = dict(name=idx.get(t, names.get(t.replace(".T", ""), t)), d1=r2(r.loc[ASOF]), prev=r2(r.loc[PREV]),
                     two_day=r2((s.loc[ASOF] / s.loc[PREV2] - 1) * 100))
out["chip_peers"] = pr
# TEL margin buy change on 12/9
ms = pd.read_parquet(D + "margin_stock_daily.parquet")
ms["date"] = pd.to_datetime(ms["date"])
mg = {}
for code, nm in [("8035", "東京エレクトロン"), ("6857", "アドバンテスト"), ("285A", "キオクシア"), ("9984", "ソフトバンクG"),
                 ("5803", "フジクラ"), ("8411", "みずほFG"), ("7974", "任天堂"), ("3350", "メタプラネット"), ("8306", "三菱UFJ")]:
    xx = ms[ms.code.astype(str).str.startswith(code)].sort_values("date").set_index("date")["buy_shs"]
    ch = (xx.pct_change() * 100).dropna()
    if len(ch) < 5:
        continue
    mg[code] = dict(name=nm, last_date=str(ch.index[-1].date()), chg_1d=r2(ch.iloc[-1]), prev_chg=r2(ch.iloc[-2]),
                    max_1d_since_first=r2(ch.max()), first=str(xx.index[0].date()))
out["margin_1d"] = mg
lastd = ms.date.max()
prevd = ms.date[ms.date < lastd].max()
a = ms[ms.date == lastd].set_index("code")
b = ms[ms.date == prevd].set_index("code")
out["margin_all_stocks"] = dict(last=str(lastd.date()), prev=str(prevd.date()),
                                n_up=int((a["buy_shs"] > b["buy_shs"].reindex(a.index)).sum()),
                                n_down=int((a["buy_shs"] < b["buy_shs"].reindex(a.index)).sum()))

# ---------- 5. Asia: today vs yesterday, Korea vs India split
asia = ["^N225", "^KS11", "^TWII", "^HSI", "000001.SS", "^NSEI", "^STI", "^JKSE", "^KLSE", "^AXJO"]
RA = pd.DataFrame({c: px[c].dropna().pct_change() * 100 for c in asia})
RA = RA[RA.index >= START]
both = pd.concat([RA.loc[PREV].rename("prev"), RA.loc[ASOF].rename("today")], axis=1).dropna()
out["asia_today_vs_prev"] = both.round(2).to_dict(orient="index")
out["asia_today_vs_prev_corr"] = r2(both.prev.corr(both.today))
# history: KOSPI >= +1.5% and Nifty <= -0.8% same day
c2 = (RA["^KS11"] >= 1.5) & (RA["^NSEI"] <= -0.8)
out["korea_up_india_down"] = dict(n_3y=int(c2.iloc[:-1].sum()), recent=[str(d.date()) for d in c2[c2].index[-6:]])
# India relative: INDA vs ACWI 1m (to yesterday's US close)
for t in ["INDA", "EWY", "EWJ", "EWT"]:
    if t in px and "ACWI" in px:
        s = (px[t] / px["ACWI"]).dropna()
        out.setdefault("rel_acwi", {})[t] = dict(d21=r2((s.iloc[-1] / s.iloc[-22] - 1) * 100),
                                                 d63=r2((s.iloc[-1] / s.iloc[-64] - 1) * 100), last=str(s.index[-1].date()))
# Nifty: count of down days in last 10, from 3y high
s_n, r_n = rets("^NSEI")
out["nifty"] = dict(down_last10=int((r_n.iloc[-10:] < 0).sum()), d21=snap["^NSEI"]["d21"], from_3y_high=snap["^NSEI"]["from_3y_high"],
                    sigma=snap["^NSEI"]["sigma"], n_as_big_3y=snap["^NSEI"]["n_as_big_3y"])
out["inr"] = snap.get("INR=X")

# ---------- 6. FX after a Fed hike: yen
s_j = px["JPY=X"].dropna()
s3 = s_j[s_j.index >= START]
out["usdjpy"] = dict(today=r2(s_j.iloc[-1]), d1=snap["JPY=X"]["d1"], d5=snap["JPY=X"]["d5"], d21=snap["JPY=X"]["d21"],
                     n_days_higher_3y=int((s3.iloc[:-1] > s_j.iloc[-1]).sum()), max_3y=r2(s3.max()), max_date=str(s3.idxmax().date()))

# ---------- 7. Growth / BTC proxy divergence
s_g, r_g = rets("2516.T")
st = 0
for v in r_g.iloc[-2::-1]:
    if v < 0:
        st += 1
    else:
        break
out["growth"] = dict(d1=snap["2516.T"]["d1"], sigma=snap["2516.T"]["sigma"], prior_down_streak=st,
                     d21=snap["2516.T"]["d21"], from_3y_high=snap["2516.T"]["from_3y_high"])
# Metaplanet vs BTC: Tokyo day t vs BTC change over the same 24h is not available; use BTC daily (UTC) of the same date
s_m, r_m = rets("3350.T")
s_b, r_b = rets("BTC-USD")
M = pd.DataFrame(dict(m=r_m, b=r_b)).dropna()
fitm = M.iloc[-251:-1]
out["metaplanet_btc"] = dict(today_m=r2(M.m.iloc[-1]), today_b=r2(M.b.iloc[-1]), corr_250=r2(fitm.m.corr(fitm.b)),
                             n_opposite_big_3y=int(((M.m >= 5) & (M.b <= -4)).iloc[:-1].sum()),
                             mstr_prev=snap.get("MSTR", {}).get("d1"), btc_d21=snap["BTC-USD"]["d21"],
                             btc_from_3y_high=snap["BTC-USD"]["from_3y_high"], m_from_3y_high=snap["3350.T"]["from_3y_high"])

# ---------- 8. Same as yesterday? Nikkei alternating signs
s_k, r_k = rets("^N225")
last = r_k.iloc[-8:]
out["n225_last8"] = [[str(d.date()), r2(v)] for d, v in last.items()]
flips = (np.sign(r_k).diff().abs() > 0).astype(int)
roll = flips.rolling(8).sum()
out["n225_sign_flips"] = dict(last8=int(roll.iloc[-1]), n_days_ge_3y=int((roll.iloc[:-1] >= roll.iloc[-1]).sum()),
                              n_days=int(roll.notna().sum() - 1))

# ---------- 9. US overnight context
out["us_prev"] = {t: snap[t] for t in ["NVDA", "^SOX", "MU", "AVGO", "TSM", "NQ=F", "ES=F", "^TNX", "^VIX", "NKD=F"] if t in snap}
out["nkd_vs_cash"] = dict(nkd=snap["NKD=F"]["close"], cash=r2(n225.loc[ASOF]), diff=r2(snap["NKD=F"]["close"] - float(n225.loc[ASOF])))

json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("snapshot",)}, ensure_ascii=False, default=str))
